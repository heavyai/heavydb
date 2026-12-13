// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#ifndef CUGEO_GEOMETRY_CUDA_API_HPP
#define CUGEO_GEOMETRY_CUDA_API_HPP
#include "cugeo/geometry/cuda/api.h"
#include <stdexcept>
#include <string>
#include <utility>

namespace cugeo::geometry::cuda {
template<class T> T descriptor() { return CUGEO_GEOMETRY_CUDA_STRUCT_INIT(T); }
class error:public std::runtime_error {
    cugeo_geometry_cuda_status status_;
public:
    error(cugeo_geometry_cuda_status s,const cugeo_geometry_cuda_diagnostic& d):std::runtime_error(d.message),status_(s) {}
    cugeo_geometry_cuda_status status() const noexcept { return status_; }
};
inline void check(cugeo_geometry_cuda_status status,const cugeo_geometry_cuda_diagnostic& diagnostic) { if (status) throw error(status,diagnostic); }
template<class T,void (*Release)(T*)> class unique_handle {
    T* value_=nullptr;
public:
    unique_handle() noexcept=default;
    explicit unique_handle(T* value) noexcept:value_(value) {}
    ~unique_handle() { Release(value_); }
    unique_handle(const unique_handle&)=delete;
    unique_handle& operator=(const unique_handle&)=delete;
    unique_handle(unique_handle&& other) noexcept:value_(other.release()) {}
    unique_handle& operator=(unique_handle&& other) noexcept { if (this!=&other) reset(other.release()); return *this; }
    T* get() const noexcept { return value_; }
    explicit operator bool() const noexcept { return value_!=nullptr; }
    T* release() noexcept { return std::exchange(value_,nullptr); }
    void reset(T* value=nullptr) noexcept { Release(std::exchange(value_,value)); }
};
using context=unique_handle<cugeo_geometry_cuda_context,cugeo_geometry_cuda_context_release>;
using geometry=unique_handle<cugeo_geometry_cuda_geometry,cugeo_geometry_cuda_geometry_release>;
using index=unique_handle<cugeo_geometry_cuda_index,cugeo_geometry_cuda_index_release>;
using result=unique_handle<cugeo_geometry_cuda_result,cugeo_geometry_cuda_result_release>;
using pair_cursor=unique_handle<cugeo_geometry_cuda_pair_cursor,cugeo_geometry_cuda_pair_cursor_release>;
using region_pair_cursor=unique_handle<cugeo_geometry_cuda_region_pair_cursor,cugeo_geometry_cuda_region_pair_cursor_release>;
using job=unique_handle<cugeo_geometry_cuda_job,cugeo_geometry_cuda_job_release>;
inline context create_context(const cugeo_geometry_cuda_context_options& options) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_context* out=nullptr;
    check(cugeo_geometry_cuda_context_create(CUGEO_GEOMETRY_CUDA_CONTRACT_DIGEST,&options,&out,&d),d); return context(out);
}
inline geometry upload(const context& c,const cugeo_geometry_cuda_geometry_desc& geometry) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_geometry* out=nullptr;
    check(cugeo_geometry_cuda_geometry_upload(c.get(),&geometry,&out,&d),d); return cugeo::geometry::cuda::geometry(out);
}
inline cugeo_geometry_cuda_geometry_info info(const context& c,const geometry& geometry) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_geometry_info>();
    check(cugeo_geometry_cuda_geometry_get_info(c.get(),geometry.get(),&out,&d),d); return out;
}
inline index prepare(const context& c,const geometry& regions,const cugeo_geometry_cuda_group_keys& keys) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_index* out=nullptr;
    check(cugeo_geometry_cuda_index_prepare(c.get(),regions.get(),&keys,&out,nullptr,&d),d); return index(out);
}
inline result evaluate_pairs(const context& c,const geometry& points,const geometry& regions,const cugeo_geometry_cuda_pairs_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_evaluate_pairs(c.get(),points.get(),regions.get(),&request,&out,nullptr,&d),d); return result(out);
}
inline result evaluate_point_region(const context& c,const geometry& points,const geometry& regions,const cugeo_geometry_cuda_point_region_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_evaluate_point_region(c.get(),points.get(),regions.get(),&request,&out,nullptr,&d),d); return result(out);
}
inline result filter_literal_region_intersects(const context& c,const geometry& literal,const geometry& rows,const cugeo_geometry_cuda_literal_region_intersects_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_filter_literal_region_intersects(c.get(),literal.get(),rows.get(),&request,&out,nullptr,&d),d); return result(out);
}
inline result evaluate_pairing(const context& c,const geometry& points,const geometry& regions,const cugeo_geometry_cuda_pairing_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_evaluate_pairing(c.get(),points.get(),regions.get(),&request,&out,nullptr,&d),d); return result(out);
}
inline result evaluate_dwithin_pairs(const context& c,const geometry& left,const geometry& right,const cugeo_geometry_cuda_dwithin_pairs_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_evaluate_dwithin_pairs(c.get(),left.get(),right.get(),&request,&out,nullptr,&d),d); return result(out);
}
inline job submit_dwithin_pairs(const context& c,const geometry& left,const geometry& right,const cugeo_geometry_cuda_dwithin_pairs_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_job* out=nullptr;
    check(cugeo_geometry_cuda_evaluate_dwithin_pairs_submit(c.get(),left.get(),right.get(),&request,&out,&d),d); return job(out);
}
inline cugeo_geometry_cuda_index_info info(const index& index) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_index_info>();
    check(cugeo_geometry_cuda_index_get_info(index.get(),&out,&d),d); return out;
}
inline result execute_prepared(const context& c,const geometry& points,const index& index,const cugeo_geometry_cuda_prepared_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_execute_prepared(c.get(),points.get(),index.get(),&request,&out,nullptr,&d),d); return result(out);
}
inline cugeo_geometry_cuda_result_info info(const result& r) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_result_info>();
    check(cugeo_geometry_cuda_result_get_info(r.get(),&out,&d),d); return out;
}
inline job submit_pairs(const context& c,const geometry& points,const geometry& regions,const cugeo_geometry_cuda_pairs_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_job* out=nullptr;
    check(cugeo_geometry_cuda_evaluate_pairs_submit(c.get(),points.get(),regions.get(),&request,&out,&d),d); return job(out);
}
inline job submit_prepared(const context& c,const geometry& points,const index& index,const cugeo_geometry_cuda_prepared_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_job* out=nullptr;
    check(cugeo_geometry_cuda_execute_prepared_submit(c.get(),points.get(),index.get(),&request,&out,&d),d); return job(out);
}
inline pair_cursor create_cursor(const context& c,const geometry& points,const index& index,const cugeo_geometry_cuda_prepared_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_pair_cursor* out=nullptr;
    check(cugeo_geometry_cuda_pair_cursor_create(c.get(),points.get(),index.get(),&request,&out,nullptr,&d),d); return pair_cursor(out);
}
inline cugeo_geometry_cuda_pair_cursor_info info(const pair_cursor& cursor) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_pair_cursor_info>();
    check(cugeo_geometry_cuda_pair_cursor_get_info(cursor.get(),&out,&d),d); return out;
}
inline cugeo_geometry_cuda_pair_cursor_telemetry telemetry(const pair_cursor& cursor) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_pair_cursor_telemetry>();
    check(cugeo_geometry_cuda_pair_cursor_get_telemetry(cursor.get(),&out,&d),d); return out;
}
inline result next(const pair_cursor& cursor,uint64_t capacity) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_pair_cursor_next(cursor.get(),capacity,&out,nullptr,&d),d); return result(out);
}
inline region_pair_cursor create_region_pair_cursor(const context& c,const index& left,const index& right,const cugeo_geometry_cuda_region_pair_request& request) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_region_pair_cursor* out=nullptr;
    check(cugeo_geometry_cuda_region_pair_cursor_create(c.get(),left.get(),right.get(),&request,&out,nullptr,&d),d); return region_pair_cursor(out);
}
inline cugeo_geometry_cuda_region_pair_cursor_info info(const region_pair_cursor& cursor) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_region_pair_cursor_info>();
    check(cugeo_geometry_cuda_region_pair_cursor_get_info(cursor.get(),&out,&d),d); return out;
}
inline cugeo_geometry_cuda_region_pair_cursor_telemetry telemetry(const region_pair_cursor& cursor) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); auto out=descriptor<cugeo_geometry_cuda_region_pair_cursor_telemetry>();
    check(cugeo_geometry_cuda_region_pair_cursor_get_telemetry(cursor.get(),&out,&d),d); return out;
}
inline result next(const region_pair_cursor& cursor,uint64_t capacity) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_region_pair_cursor_next(cursor.get(),capacity,&out,nullptr,&d),d); return result(out);
}
inline result wait(const job& j) {
    auto d=descriptor<cugeo_geometry_cuda_diagnostic>(); cugeo_geometry_cuda_result* out=nullptr;
    check(cugeo_geometry_cuda_job_wait(j.get(),UINT64_MAX,&d),d); check(cugeo_geometry_cuda_job_get_result(j.get(),&out,&d),d); return result(out);
}
}
#endif
