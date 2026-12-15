// Copyright (c) 2008-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-FileCopyrightText: Copyright (c) 2026 thomthehound
// SPDX-License-Identifier: Apache-2.0
#include "native/scene.h"
#include "foundation/PxMathUtils.h"

namespace fyzz::native {

Transform Scene::validated_pose(Transform pose) {
    const auto p=pose.position;
    auto& q=pose.orientation;
    const float length=std::sqrt(q.x*q.x+q.y*q.y+q.z*q.z+q.w*q.w);
    if(!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z) ||
       !std::isfinite(length) || std::abs(length-1.0f)>=1.0e-2f)
        throw std::invalid_argument("Rigid transform must be finite and sane");
    q={q.x/length,q.y/length,q.z/length,q.w/length};
    return pose;
}

void Scene::refresh_shape_links(BodyId id) {
    auto& body=actors_[id];
    const auto prior_first=body.first_simulation_shape;
    const auto prior_count=body.simulation_shape_count;
    body.first_simulation_shape=invalid_shape;
    body.simulation_shape_count=0;
    ShapeId previous=invalid_shape;
    const auto link=[&](ShapeId shape,ShapeId next) {
        auto& value=shapes_[shape];
        if(value.next_simulation_shape==next)return;
        if(gpu_broadphase_)gpu_broadphase_->mark_shape_bounds_changed(shape,value.contact_offset);
        value.next_simulation_shape=next;
    };
    for(ShapeId i=body.first_shape;i!=invalid_shape;i=shapes_[i].next) {
        auto& shape=shapes_[i];
        if(!shape.simulation_shape_enabled || shape.geometry==Geometry::Plane || !shape.device_cache_supported)continue;
        if(previous==invalid_shape)body.first_simulation_shape=i;
        else link(previous,i);
        previous=i;
        ++body.simulation_shape_count;
    }
    if(previous!=invalid_shape)link(previous,invalid_shape);
    if(gpu_broadphase_ && (prior_first!=body.first_simulation_shape ||
                           prior_count!=body.simulation_shape_count)) {
        if(body.motion==Motion::Dynamic &&
           (prior_count==0u)!=(body.simulation_shape_count==0u)) {
            gpu_dy_activity_retainable_=false;
            if(gpu_dy_early_graph_valid_ &&
               gpu_dy_find_source_body_index(id)!=invalid_solver_row) {
                if(prior_count==0u)++gpu_dy_graph_shape_sources_;
                else --gpu_dy_graph_shape_sources_;
            }
        }
        mark_gpu_dy_actor_edit(id);
        gpu_broadphase_->invalidate_gpu_dy_actor_numerical(id);
    }
}

void Scene::wake_shape_partners(ShapeId id) {
    const BodyId body=shapes_[id].body;
    if(body>=speculative_node_first_.size())return;
    std::vector<EdgeIndex> wake_edges;
    for(auto instance=speculative_node_first_[body];instance!=invalid_instance;) {
        const auto edge_id=static_cast<EdgeIndex>(instance/2u);
        const auto& edge=island_edges_[edge_id];
        instance=edge.speculative[instance&1u].next;
        if(edge.type==IslandEdgeType::ContactManager && edge.connected &&
           (edge.shapes.a==id || edge.shapes.b==id))
            wake_edges.push_back(edge_id);
    }
    // Wake events retain the order of the last Gu publication.
    std::sort(wake_edges.begin(),wake_edges.end(),[&](EdgeIndex a,EdgeIndex b) {
        return manifold_by_edge_[a].index<manifold_by_edge_[b].index;
    });
    for(EdgeIndex edge_id:wake_edges) {
        const Pair bodies=island_edges_[edge_id].pair;
        const BodyId other=bodies.a==body?bodies.b:bodies.a;
        auto& partner=actors_[other];
        if(partner.alive && partner.motion==Motion::Dynamic) {
            if(partner.sleeping && !partner.activating)queue_node_activation(other);
            partner.activating|=partner.sleeping;
            authored_activation_pending_|=partner.sleeping;
            partner.sleeping=false;
            partner.ready_for_sleep=false;
            publish_gpu_dy_candidate_activity(other);
            mark_gpu_dy_actor_edit(other);
            partner.gpu_dy_motion_dirty|=gpu_dy_reuse_actor_sleep;
            partner.wake_counter=std::max(partner.wake_counter,0.4f);
            partner.sleep_linear_acc={};
            partner.sleep_angular_acc={};
        }
    }
}

void Scene::detach_shape(ShapeId id) {
    auto& shape=require_shape(id);
    auto& actor=actors_[shape.body];
    speculative_islands_.activating_nodes.reserve(actors_.size());
    accurate_islands_.activating_nodes.reserve(actors_.size());
    if(gpu_broadphase_)gpu_broadphase_->retire_shape(id);
    invalidate_contact_history(id,false,false);
    wake_shape_partners(id);
    if(shape.previous!=invalid_shape)shapes_[shape.previous].next=shape.next;
    else actor.first_shape=shape.next;
    if(shape.next!=invalid_shape)shapes_[shape.next].previous=shape.previous;
    --actor.shape_count;
    if(rigid_node(actor.motion))--rigid_shape_count_;
    if(shape.geometry==Geometry::Plane && shape.simulation_shape_enabled)--active_plane_count_;
    shape.alive=false;
    refresh_shape_links(shape.body);
    std::erase(live_shape_ids_,id);
    broadphase_endpoint_membership_dirty_=true;
    gpu_pair_refilter_dirty_=true;
    gpu_broadphase_snapshot_current_=false;
    plane_pair_membership_dirty_=true;
    dirty_=true;
}
void Scene::set_shape_local_pose(ShapeId id,Transform pose) {
    pose=validated_pose(pose);
    auto& shape=require_shape(id);
    if(shape.geometry==Geometry::Plane)
        throw std::logic_error("Horizontal floor has a fixed local pose");
    speculative_islands_.activating_nodes.reserve(actors_.size());
    accurate_islands_.activating_nodes.reserve(actors_.size());
    if(gpu_broadphase_)gpu_broadphase_->mark_shape_bounds_changed(id,shape.contact_offset);
    invalidate_contact_history(id,false,true);
    wake_shape_partners(id);
    shape.local_pose=pose;
    refresh_shape_pose(shape);
    shape.cached_bounds_current=false;
    gpu_broadphase_snapshot_current_=false;
    dirty_=true;
    if(actors_[shape.body].motion==Motion::Dynamic)
        set_velocity(shape.body,actors_[shape.body].velocity);
}

BodyMassProperties Scene::body_mass_properties(BodyId id) const {
    const auto& body=require(id);
    if(body.motion==Motion::Static)
        throw std::logic_error("Static body has no mass properties");
    return {body.inverse_mass,body.inverse_inertia_local,body.mass_local_pose};
}
void Scene::update_mass_properties(BodyId id,float density) {
    auto& body=require(id);
    if(body.motion==Motion::Static)
        throw std::logic_error("Static body has no mass properties");
    if(!std::isfinite(density) || density<=0.0f)
        throw std::invalid_argument("Mass density must be positive and finite");
    using namespace physx;
    // PxMassProperties: rotate each shape tensor, sum about the weighted
    // center of mass with the parallel-axis theorem, then diagonalize.
    const auto unit_mass=[](const Shape& shape) {
        if(shape.geometry==Geometry::Box)
            return shape.half_extents.x*shape.half_extents.y*shape.half_extents.z*8.0f;
        if(shape.geometry==Geometry::Convex)
            return static_cast<float>(shape.convex->mass_properties().volume);
        if(shape.geometry==Geometry::Sphere)
            return (4.0f/3.0f)*PxPi*shape.radius*shape.radius*shape.radius;
        if(shape.geometry==Geometry::Capsule)
            return PxPi*shape.radius*shape.radius*
                (2.0f*shape.capsule_half_height+(4.0f/3.0f)*shape.radius);
        throw std::logic_error("Plane geometry has no finite mass");
    };
    float mass=0.0f;
    PxVec3 center(0.0f);
    for(ShapeId i=body.first_shape;i!=invalid_shape;i=shapes_[i].next) {
        const auto& shape=shapes_[i];
        if(!shape.simulation_shape_enabled)continue;
        const float m=unit_mass(shape)*density;
        mass+=m;
        const auto q=shape.local_pose.orientation;
        const PxQuat rotation(q.x,q.y,q.z,q.w);
        PxVec3 local(shape.local_pose.position.x,shape.local_pose.position.y,
                     shape.local_pose.position.z);
        if(shape.geometry==Geometry::Convex) {
            const auto cm=shape.convex->mass_properties().center;
            local+=rotation.rotate(PxVec3(cm.x,cm.y,cm.z));
        }
        center+=local*m;
    }
    if(!PxIsFinite(mass) || mass<=0.0f || !center.isFinite())
        throw std::invalid_argument("Compound mass outside supported range");
    center/=mass;
    PxMat33 tensor(PxZero);
    for(ShapeId i=body.first_shape;i!=invalid_shape;i=shapes_[i].next) {
        const auto& shape=shapes_[i];
        if(!shape.simulation_shape_enabled)continue;
        const float m=unit_mass(shape)*density;
        PxMat33 local_tensor(PxZero);
        const auto q=shape.local_pose.orientation;
        const PxQuat orientation(q.x,q.y,q.z,q.w);
        PxVec3 local_center(shape.local_pose.position.x,
                            shape.local_pose.position.y,
                            shape.local_pose.position.z);
        if(shape.geometry==Geometry::Convex) {
            const auto& properties=shape.convex->mass_properties();
            const auto& c=properties.inertia_columns;
            local_tensor=PxMat33(
                PxVec3(c[0].x,c[0].y,c[0].z)*density,
                PxVec3(c[1].x,c[1].y,c[1].z)*density,
                PxVec3(c[2].x,c[2].y,c[2].z)*density);
            const auto shape_center=properties.center;
            local_center+=orientation.rotate(
                PxVec3(shape_center.x,shape_center.y,shape_center.z));
        } else {
            PxVec3 diagonal;
            if(shape.geometry==Geometry::Box) {
                const auto h=shape.half_extents;
                diagonal=PxVec3(h.y*h.y+h.z*h.z,h.x*h.x+h.z*h.z,
                                h.x*h.x+h.y*h.y)*(m/3.0f);
            } else if(shape.geometry==Geometry::Capsule) {
                const float r=shape.radius,h=shape.capsule_half_height;
                const float cylinder=density*PxPi*r*r*(2.f*h);
                const float sphere=density*(4.f/3.f)*PxPi*r*r*r;
                const float axial=(0.5f*cylinder+0.4f*sphere)*r*r;
                const float transverse=cylinder*(0.25f*r*r+h*h/3.f)+
                    sphere*(0.4f*r*r+h*(h+0.75f*r));
                diagonal=PxVec3(axial,transverse,transverse);
            } else diagonal=PxVec3((2.0f/5.0f)*m*shape.radius*shape.radius);
            local_tensor=PxMat33::createDiagonal(diagonal);
        }
        const PxMat33 rotation(orientation);
        const PxVec3 d=local_center-center;
        tensor+=rotation*local_tensor*rotation.getTranspose();
        tensor+=(PxMat33::createDiagonal(PxVec3(d.dot(d)))-PxMat33(d*d.x,d*d.y,d*d.z))*m;
    }
    if(!tensor.column0.isFinite() || !tensor.column1.isFinite() || !tensor.column2.isFinite())
        throw std::invalid_argument("Compound inertia outside supported range");
    PxQuat axes;
    const PxVec3 inertia=PxDiagonalize(tensor,axes);
    const PxVec3 inverse(1.0f/inertia.x,1.0f/inertia.y,1.0f/inertia.z);
    const float inverse_mass=1.0f/mass;
    if(!inverse.isFinite() || inverse.minElement()<=0.0f ||
       !PxIsFinite(inverse_mass) || inverse_mass<=0.0f || !axes.isFinite())
        throw std::invalid_argument("Compound inverse mass/inertia outside supported range");
    // Friction anchors are expressed in the old mass frames.
    erase_body_friction_history(id);
    if(body.motion==Motion::Dynamic &&
       (!body.angular_inertia_available || body.inverse_mass<=0.f)) {
        gpu_dy_activity_retainable_=false;
        gpu_dy_early_graph_valid_=false;
    }
    mark_gpu_dy_actor_edit(id);
    if(gpu_broadphase_)gpu_broadphase_->invalidate_gpu_dy_actor_metadata(id);
    body.inverse_mass=inverse_mass;
    body.inverse_inertia_local={inverse.x,inverse.y,inverse.z};
    body.mass_local_pose={{center.x,center.y,center.z},{axes.x,axes.y,axes.z,axes.w}};
    body.angular_inertia_available=true;
    body.density=density;
    dirty_=true;
}
} // namespace fyzz::native
