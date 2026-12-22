#include "nnpot.h"
#include "pjrt_internal.hpp"
#include "gpu_model.hpp"
template<class F> nnpot_status protect(F f) noexcept {
    last[0] = 0;
    try { f(); return NNPOT_OK; }
    catch (const std::invalid_argument& e) {
        std::snprintf(last, sizeof last, "%s", e.what());
        return NNPOT_INVALID;
    } catch (const std::exception& e) {
        std::snprintf(last, sizeof last, "%s", e.what());
    } catch (...) { std::snprintf(last, sizeof last, "unknown native failure"); }
    return NNPOT_RUNTIME;
}
struct nnpot_handle {
    Session session;
    Header h;
    LoadedExecutable loaded;
    std::array<Buffer,6> inputs;
    bool ready=false;
    nnpot_handle(const nnpot_config& cfg, Header header):session(cfg.plugin,cfg.target),h(header) {
        require(h.plugin==session.plugin,"plugin digest mismatch");
        require(h.device==sha(session.kind.data(),session.kind.size()),"device mismatch");
        ARGS(Executable_DeserializeAndLoad,a);
        a.client=session.client.get();
        a.serialized_executable=static_cast<const char*>(cfg.package)+sizeof h;
        a.serialized_executable_size=h.payload;
        CALL(Executable_DeserializeAndLoad,a);
        loaded.reset(a.loaded_executable);
        verifyOutput(loaded.get(),h);
    }
};
const char* nnpot_error() { return last; }
void nnpot_release(nnpot_handle* h) { delete h; }

nnpot_status nnpot_load(const nnpot_config* c,nnpot_handle** out) {
    return protect([&]{
        require(out,"null handle output");
        *out=nullptr;
        require(c && c->size>=sizeof *c && c->abi==NNPOT_ABI,"wrong config ABI");
        const Header h=openPackage(c->package,c->bytes);
        require(!single(h),"fp32 package needs the device path");
        *out=new nnpot_handle(*c,h);
    });
}
static void waitFor(PJRT_Event* event) {
    Event owned(event);
    require(event,"missing completion event");
    ARGS(Event_Await,w);
    w.event=event;
    CALL(Event_Await,w);
}
static void finiteArray(const double* data,size_t n) {
    require(data && std::all_of(data,data+n,[](double x){return std::isfinite(x);}),
            "missing or non-finite tensor");
}
nnpot_status nnpot_bind(nnpot_handle* p,const nnpot_frame* f) {
    return protect([&]{
        require(p,"null handle");
        p->ready=false;
        require(f && f->size>=sizeof *f && f->abi==NNPOT_ABI,"wrong frame ABI");
        require(f->atoms==p->h.atoms && f->capacity==p->h.capacity,"shape mismatch");
        require(f->edges<=f->capacity,"directed edge capacity exceeded");
        require(!f->edges || (f->src && f->dst && f->image),"missing graph");
        finiteArray(f->x,3*f->atoms);
        finiteArray(f->box,9);
        const auto* b=f->box;
        double det=b[0]*(b[4]*b[8]-b[5]*b[7])+b[1]*(b[5]*b[6]-b[3]*b[8])
                   +b[2]*(b[3]*b[7]-b[4]*b[6]);
        require(std::isfinite(det) && det>0,"invalid box");
        for (int i=0;i<3;++i) {
            auto u=b+3*((i+1)%3), v=b+3*((i+2)%3);
            auto area=std::hypot(u[1]*v[2]-u[2]*v[1],u[2]*v[0]-u[0]*v[2],u[0]*v[1]-u[1]*v[0]);
            require(det>(water(p->h) ? 1.2 : .8)*area,"box too small for cutoff");
        }
        const int64_t n=f->atoms,c=f->capacity;
        std::vector<int32_t> src(c),dst(c),image(3*c),mask(c);
        std::set<std::array<int64_t,5>> edges;
        for (uint32_t i=0;i<f->edges;++i) {
            src[i]=f->src[i]; dst[i]=f->dst[i]; mask[i]=1;
            require(src[i]>=0 && src[i]<n && dst[i]>=0 && dst[i]<n && src[i]!=dst[i],
                    "invalid atom index or self edge");
            const auto* m=f->image+3*i;
            std::copy_n(m,3,image.data()+3*i);
            require(edges.insert({src[i],dst[i],m[0],m[1],m[2]}).second,"duplicate edge");
        }
        for (auto e:edges)
            require(edges.count({e[1],e[0],-e[2],-e[3],-e[4]}),"missing reverse edge");
        if (water(p->h)) {
            require(f->edges==6,"MP-small probe requires a complete OHH graph");
            std::set<std::pair<int,int>> distinct;
            for(const auto& e:edges) {
                require(distinct.emplace(e[0],e[1]).second,"duplicate OHH pair");
                double r2=0;
                for(int k=0;k<3;++k) {
                    double d=f->x[3*e[0]+k]-f->x[3*e[1]+k];
                    for(int j=0;j<3;++j) d+=e[2+j]*b[3*j+k];
                    r2+=d*d;
                }
                require(r2>0 && r2<.6*.6,"OHH edge outside supported distance");
            }
        }
        const void* data[]={f->x,b,src.data(),dst.data(),image.data(),mask.data()};
        const int64_t shape[][2]={{n,3},{3,3},{c,0},{c,0},{c,3},{c,0}};
        for (int i=0;i<6;++i) {
            ARGS(Client_BufferFromHostBuffer,a);
            a.client=p->session.client.get(); a.device=p->session.device;
            a.data=data[i]; a.type=i<2 ? PJRT_Buffer_Type_F64 : PJRT_Buffer_Type_S32;
            a.dims=shape[i]; a.num_dims=shape[i][1] ? 2 : 1;
            a.host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
            CALL(Client_BufferFromHostBuffer,a);
            p->inputs[i].reset(a.buffer);
            waitFor(a.done_with_host_buffer);
        }
        p->ready=true;
    });
}
nnpot_status nnpot_enqueue(nnpot_handle* p,const nnpot_output* out) {
    return protect([&]{
        require(p && p->ready,"bind a fresh frame first");
        p->ready=false;
        require(out && out->size>=sizeof *out && out->abi==NNPOT_ABI,"wrong output ABI");
        const auto nf=3*p->h.atoms, ns=9*p->h.strain;
        require(out->energy && out->forces && out->force_count==nf &&
                out->strain_count==ns && bool(out->strain)==bool(ns),"wrong output buffers");
        PJRT_Buffer* inputs[6];
        for(int i=0;i<6;++i) inputs[i]=p->inputs[i].get();
        PJRT_Buffer** in=inputs;
        PJRT_Buffer* result=nullptr;
        PJRT_Buffer** outputs=&result;
        int64_t keep[]={0,1,2,3,4,5};
        PJRT_ExecuteOptions options{};
        options.struct_size=PJRT_ExecuteOptions_STRUCT_SIZE;
        options.non_donatable_input_indices=keep;
        options.num_non_donatable_input_indices=6;
        ARGS(LoadedExecutable_Execute,e);
        e.executable=p->loaded.get(); e.options=&options;
        e.num_devices=1; e.num_args=6; e.argument_lists=&in; e.output_lists=&outputs;
        CALL(LoadedExecutable_Execute,e);
        Buffer owned(result);
        std::vector<double> tmp(1+nf+ns);
        ARGS(Buffer_ToHostBuffer,a);
        a.src=result; a.dst=tmp.data(); a.dst_size=tmp.size()*sizeof(double);
        CALL(Buffer_ToHostBuffer,a);
        waitFor(a.event);
        finiteArray(tmp.data(),tmp.size());
        *out->energy=tmp[0];
        std::copy_n(tmp.data()+1,nf,out->forces);
        if (ns) std::copy_n(tmp.data()+1+nf,ns,out->strain);
    });
}


// The public API keeps the deserialized executable alive for outstanding bindings.
struct gmx_nnpot_aot_handle {
    std::shared_ptr<nnpot_handle> model;
    std::shared_ptr<GpuModel> gpu;  // set instead of model for fp32 packages
};
struct gmx_nnpot_aot_binding {
    std::shared_ptr<nnpot_handle> model;
    std::shared_ptr<GpuModel> gpu;
    void* stream{};
};
namespace {
using Status = gmx_nnpot_aot_status_t;
using Tensor = gmx_nnpot_aot_tensor_desc_t;
Status fail(Status status, const char* msg) noexcept {
    std::snprintf(last,sizeof last,"%s",msg);
    return status;
}
template<typename T> T* tensor(const Tensor& t, gmx_nnpot_aot_dtype_t type,
                               int64_t rows,int64_t cols=0,bool output=false) {
    require(t.struct_size>=sizeof t && t.data && t.dtype==type &&
            t.memory_space==GMX_NNPOT_AOT_MEM_HOST &&
            (t.ownership==GMX_NNPOT_AOT_OWNERSHIP_BORROWED_MUTABLE ||
              (!output && t.ownership==GMX_NNPOT_AOT_OWNERSHIP_BORROWED_READONLY)) &&
            uintptr_t(t.data)%alignof(T)==0,"invalid host tensor or ownership");
    require(t.rank==(cols?2u:1u) && t.dims[0]==rows && (!cols || t.dims[1]==cols),
            "tensor shape mismatch");
    const int64_t width=sizeof(T);
    require((!t.byte_strides[0] && (!cols || !t.byte_strides[1])) ||
            (t.byte_strides[0]==width*(cols?cols:1) && (!cols || t.byte_strides[1]==width)),
            "expected contiguous tensor");
    return static_cast<T*>(t.data);
}
// Status for the load error described by last_error().
Status loadFailure(bool runtime) {
    if (std::strstr(last,"device mismatch") || std::strstr(last,"target mismatch"))
        return GMX_NNPOT_AOT_ERR_DEVICE_MISMATCH;
    return runtime || std::strstr(last,"plugin") ? GMX_NNPOT_AOT_ERR_PLUGIN_LOAD : GMX_NNPOT_AOT_ERR_PACKAGE_CORRUPT;
}
// Run f on the device path and translate exceptions.
template<class F> Status onDevice(gmx_nnpot_aot_binding* binding,F f) noexcept {
    last[0]=0;
    if (!binding || !binding->gpu)
        return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"needs a binding of an fp32 package");
    try { f(*binding->gpu); return GMX_NNPOT_AOT_OK; }
    catch (const CapacityError& e) { return fail(GMX_NNPOT_AOT_ERR_CAPACITY_EXCEEDED,e.what()); }
    catch (const std::invalid_argument& e) { return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,e.what()); }
    catch (const std::exception& e) { return fail(GMX_NNPOT_AOT_ERR_EXECUTION_FAILED,e.what()); }
}
}
const char* gmx_nnpot_aot_last_error() { return last; }
void gmx_nnpot_aot_release(gmx_nnpot_aot_handle_t* h) { delete h; }
void gmx_nnpot_aot_release_binding(gmx_nnpot_aot_binding_t* b) { delete b; }

Status gmx_nnpot_aot_load(const gmx_nnpot_aot_load_args_t* a) try {
    if (!a || a->struct_size<sizeof *a || !a->out_handle)
        return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"invalid load args");
    *a->out_handle=nullptr;
    if (a->abi_major!=GMX_NNPOT_AOT_ABI_MAJOR || a->abi_minor>GMX_NNPOT_AOT_ABI_MINOR)
        return fail(GMX_NNPOT_AOT_ERR_ABI_MISMATCH,"unsupported ABI");
    if (a->device_ordinal!=0 && a->device_ordinal!=-1)
        return fail(GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET,"use -1 for CPU or 0 for CUDA");
    if (!a->pjrt_plugin_path || a->pjrt_plugin_path[0]!='/' || !a->package_bytes)
        return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"absolute plugin and package required");
    try {
        if (single(readHeader(a->package_bytes,a->package_size))) {
            if (a->device_ordinal!=0)
                return fail(GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET,"fp32 package requires the CUDA device");
            const Header h=openPackage(a->package_bytes,a->package_size);
            *a->out_handle=new gmx_nnpot_aot_handle{
                nullptr,std::make_shared<GpuModel>(a->pjrt_plugin_path,static_cast<const char*>(a->package_bytes),h)};
            return GMX_NNPOT_AOT_OK;
        }
    } catch (const std::exception& e) {
        fail(GMX_NNPOT_AOT_OK,e.what());
        return loadFailure(!dynamic_cast<const std::invalid_argument*>(&e));
    }
    nnpot_config cfg{sizeof cfg,NNPOT_ABI,a->pjrt_plugin_path,
                     a->device_ordinal==-1?"cpu":"cuda",a->package_bytes,a->package_size};
    nnpot_handle* raw=nullptr;
    auto status=nnpot_load(&cfg,&raw);
    if(status!=NNPOT_OK) return loadFailure(status==NNPOT_RUNTIME);
    std::shared_ptr<nnpot_handle> model(raw,nnpot_release);
    *a->out_handle=new gmx_nnpot_aot_handle{std::move(model),nullptr};
    return GMX_NNPOT_AOT_OK;
} catch (...) { return fail(GMX_NNPOT_AOT_ERR_EXECUTION_FAILED,"load failed"); }

Status gmx_nnpot_aot_bind(const gmx_nnpot_aot_bind_args_t* a) try {
    last[0]=0;
    if (!a || a->struct_size<sizeof *a || !a->out_binding)
        return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"invalid bind args");
    *a->out_binding=nullptr;
    if(!a->handle) return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"missing handle");
    if(a->handle->gpu) {
        const auto& g=a->handle->gpu->h;
        if(!a->cuda_stream) return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"device path needs a CUDA stream");
        if(a->edge_capacity>g.capacity)
            return fail(GMX_NNPOT_AOT_ERR_CAPACITY_EXCEEDED,"capacity exceeds package");
        if(a->num_atoms!=g.atoms || a->edge_capacity!=g.capacity || (a->requested_outputs & ~7u))
            return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"package shape or outputs mismatch");
        *a->out_binding=new gmx_nnpot_aot_binding{nullptr,a->handle->gpu,a->cuda_stream};
        return GMX_NNPOT_AOT_OK;
    }
    if(a->cuda_stream) return fail(GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET,"host reference only");
    const auto& h=a->handle->model->h;
    if(a->edge_capacity>h.capacity)
        return fail(GMX_NNPOT_AOT_ERR_CAPACITY_EXCEEDED,"capacity exceeds package");
    if(a->num_atoms!=h.atoms || a->edge_capacity!=h.capacity ||
       a->requested_outputs!=(h.strain?7u:3u))
        return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"package shape or outputs mismatch");
    *a->out_binding=new gmx_nnpot_aot_binding{a->handle->model,nullptr,nullptr};
    return GMX_NNPOT_AOT_OK;
} catch (...) { return fail(GMX_NNPOT_AOT_ERR_EXECUTION_FAILED,"bind failed"); }

Status gmx_nnpot_aot_enqueue(const gmx_nnpot_aot_enqueue_args_t* a) try {
    if (!a || a->struct_size<sizeof *a || !a->binding)
        return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,"invalid enqueue args");
    if(a->binding->gpu) return fail(GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET,"use set_graph and launch for fp32 packages");
    if(a->wait_event || a->signal_event)
        return fail(GMX_NNPOT_AOT_ERR_UNSUPPORTED_TARGET,"the host path has no event support");
    auto* model=a->binding->model.get();
    const auto n=model->h.atoms, c=model->h.capacity;
    auto x=tensor<double>(a->positions,GMX_NNPOT_AOT_DTYPE_F64,n,3);
    auto box=tensor<double>(a->box,GMX_NNPOT_AOT_DTYPE_F64,3,3);
    auto src=tensor<int32_t>(a->src_indices,GMX_NNPOT_AOT_DTYPE_I32,c);
    auto dst=tensor<int32_t>(a->dst_indices,GMX_NNPOT_AOT_DTYPE_I32,c);
    auto shifts=tensor<int32_t>(a->edge_shifts,GMX_NNPOT_AOT_DTYPE_I32,c,3);
    auto mask=tensor<uint8_t>(a->edge_mask,GMX_NNPOT_AOT_DTYPE_U8,c);
    auto energy=tensor<double>(a->out_energy,GMX_NNPOT_AOT_DTYPE_F64,1,0,true);
    auto force=tensor<double>(a->out_forces,GMX_NNPOT_AOT_DTYPE_F64,n,3,true);
    auto strain=model->h.strain?tensor<double>(a->out_strain_deriv,GMX_NNPOT_AOT_DTYPE_F64,3,3,true):nullptr;
    std::vector<int32_t> s,d,im;
    for(uint32_t i=0;i<c;++i) {
        require(mask[i]<=1,"mask must contain only 0 or 1");
        if(!mask[i]) continue;
        s.push_back(src[i]); d.push_back(dst[i]);
        im.insert(im.end(),shifts+3*i,shifts+3*i+3);
    }
    nnpot_frame frame{sizeof frame,NNPOT_ABI,n,c,uint32_t(s.size()),x,box,s.data(),d.data(),im.data()};
    nnpot_output out{sizeof out,NNPOT_ABI,energy,force,strain,3*n,9*model->h.strain};
    auto status=nnpot_bind(model,&frame);
    if(status==NNPOT_INVALID) return GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT;
    if(status!=NNPOT_OK || nnpot_enqueue(model,&out)!=NNPOT_OK)
        return GMX_NNPOT_AOT_ERR_EXECUTION_FAILED;
    return GMX_NNPOT_AOT_OK;
} catch (const std::invalid_argument& e) {
    return fail(GMX_NNPOT_AOT_ERR_INVALID_ARGUMENT,e.what());
} catch (...) { return fail(GMX_NNPOT_AOT_ERR_EXECUTION_FAILED,"enqueue failed"); }

Status gmx_nnpot_aot_package_info(const void* bytes,size_t size,gmx_nnpot_aot_package_info_t* info) try {
    require(info && info->struct_size>=sizeof *info,"invalid package info");
    const Header h=readHeader(bytes,size);
    info->precision=single(h)?GMX_NNPOT_AOT_DTYPE_F32:GMX_NNPOT_AOT_DTYPE_F64;
    info->num_atoms=h.atoms;
    info->edge_capacity=h.capacity;
    return GMX_NNPOT_AOT_OK;
} catch (const std::exception& e) { return fail(GMX_NNPOT_AOT_ERR_PACKAGE_CORRUPT,e.what()); }

Status gmx_nnpot_aot_set_graph(gmx_nnpot_aot_binding_t* binding,const gmx_nnpot_aot_graph_t* g) {
    return onDevice(binding,[&](GpuModel& model) {
        require(g && g->struct_size>=sizeof *g && (!g->num_edges || (g->src && g->dst && g->shifts)),"invalid graph");
        model.setGraph(g->num_edges,g->src,g->dst,g->shifts);
    });
}
Status gmx_nnpot_aot_launch(gmx_nnpot_aot_binding_t* binding,const gmx_nnpot_aot_step_t* s) {
    return onDevice(binding,[&](GpuModel& model) {
        require(s && s->struct_size>=sizeof *s && s->positions && s->box && s->forces,"invalid step");
        model.setBox(s->box);
        model.launch(*s,binding->stream);
    });
}
