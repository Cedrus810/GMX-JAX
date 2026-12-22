#pragma once
// fp32 device path. Coordinates are borrowed from the caller's device buffer,
// graph and box stay resident on the device between updates,
// outputs are copied device-to-device on the caller's stream. The host never
// waits for the GPU except to bound the queue at `slots` outstanding steps.
#include "pjrt_internal.hpp"
#include "cuda_driver.hpp"

namespace {
// Copied from XLA 571b44e57674194ab441648fa3feb3f43e43ef2a
// xla/pjrt/c/pjrt_c_api_stream_extension.h, see also interop/b2_cuda_probe.cpp.
struct GetStreamArgs { size_t struct_size; PJRT_Device* device; intptr_t stream; };
struct WaitStreamArgs { size_t struct_size; intptr_t stream; PJRT_Buffer* buffer; };
struct StreamExtension {
    PJRT_Extension_Base base;
    PJRT_Error* (*get_stream)(GetStreamArgs*);
    PJRT_Error* (*wait_stream)(WaitStreamArgs*);
};

struct CapacityError : std::runtime_error { using std::runtime_error::runtime_error; };

struct GpuModel {
    using Handle = CudaDriver::Handle;
    static constexpr int slots = 2;  // same depth as the B2 asynchronous probe
    struct Pending {
        PJRT_Buffer* output{};
        Handle begin{}, ready{}, consumed{};
    };
    struct Current {  // make the shared primary context current for this scope
        const CudaDriver& cu;
        Current(const CudaDriver& c, Handle context):cu(c) { cu.check(cu.push(context),"cuCtxPushCurrent"); }
        ~Current() { Handle old; cu.pop(&old); }
    };

    const CudaDriver& cu=CudaDriver::get();
    Handle context=CudaDriver::primaryContext();
    Session session;
    Header h;
    LoadedExecutable loaded;
    const StreamExtension* ext{};
    intptr_t external{};
    std::array<float,9> box{};
    std::array<Buffer,5> resident;  // box, src, dst, image, mask
    std::array<Pending,slots> pending;
    uint64_t step=0;

    GpuModel(const char* plugin,const char* package,Header header):session(plugin,"cuda",true),h(header) {
        require(h.plugin==session.plugin,"plugin digest mismatch");
        require(h.device==sha(session.kind.data(),session.kind.size()),"device mismatch");
        for (auto* e=api->extension_start; e; e=e->next)
            if (e->type==PJRT_Extension_Type_Stream) ext=reinterpret_cast<const StreamExtension*>(e);
        require(ext && ext->get_stream && ext->wait_stream,"plugin has no stream extension");
        GetStreamArgs s{sizeof s,session.device,0};
        check(ext->get_stream(&s),"get_stream");
        external=s.stream;
        ARGS(Executable_DeserializeAndLoad,a);
        a.client=session.client.get();
        a.serialized_executable=package+sizeof h;
        a.serialized_executable_size=h.payload;
        CALL(Executable_DeserializeAndLoad,a);
        loaded.reset(a.loaded_executable);
        verifyOutput(loaded.get(),h);
        Current scope(cu,context);
        for (auto& p:pending) {
            cu.check(cu.eventCreate(&p.begin,2),"cuEventCreate");     // no timing
            cu.check(cu.eventCreate(&p.ready,2),"cuEventCreate");
            cu.check(cu.eventCreate(&p.consumed,2),"cuEventCreate");
        }
    }
    ~GpuModel() {
        Handle old;
        if (cu.push(context)) return;
        for (auto& p:pending) {
            if (p.output) { cu.eventSynchronize(p.consumed); drop(p); }
            cu.eventDestroy(p.begin);
            cu.eventDestroy(p.ready);
            cu.eventDestroy(p.consumed);
        }
        cu.pop(&old);
    }

    static void drop(Pending& p) noexcept {
        ARGS(Buffer_DecreaseExternalReferenceCount,r);
        r.buffer=p.output;
        discard(api->PJRT_Buffer_DecreaseExternalReferenceCount(&r));
        Buffer owned(p.output);
        p.output=nullptr;
    }
    // Wait for the step that last used this slot and report its execution status.
    void retire(Pending& p) {
        if (!p.output) return;
        const int code=cu.eventSynchronize(p.consumed);
        ARGS(Buffer_ReadyEvent,r);
        r.buffer=p.output;
        PJRT_Error* error=api->PJRT_Buffer_ReadyEvent(&r);
        if (!error) {
            Event owned(r.event);
            ARGS(Event_Await,w);
            w.event=r.event;
            error=api->PJRT_Event_Await(&w);
        }
        drop(p);
        check(error,"previous step");
        cu.check(code,"previous step");
    }
    void upload(int slot,const void* data,PJRT_Buffer_Type type,const int64_t* dims,size_t rank) {
        ARGS(Client_BufferFromHostBuffer,a);
        a.client=session.client.get(); a.device=session.device;
        a.data=data; a.type=type; a.dims=dims; a.num_dims=rank;
        a.host_buffer_semantics=PJRT_HostBufferSemantics_kImmutableOnlyDuringCall;
        CALL(Client_BufferFromHostBuffer,a);
        Event done(a.done_with_host_buffer);
        resident[slot].reset(a.buffer);
    }
    void setBox(const float* b) {
        if (resident[0] && std::equal(box.begin(),box.end(),b)) return;
        require(std::all_of(b,b+9,[](float v){return std::isfinite(v);}),"non-finite box");
        std::copy_n(b,9,box.begin());
        const int64_t dims[]={3,3};
        upload(0,box.data(),PJRT_Buffer_Type_F32,dims,2);
    }
    // Pads the arrays to the capacity compiled into the program.
    void setGraph(uint32_t edges,const int32_t* src,const int32_t* dst,const int32_t* image) {
        const size_t c=h.capacity;
        if (edges>c)
            throw CapacityError(std::to_string(edges)+" directed edges exceed the compiled capacity "+std::to_string(c));
        require(!water(h) || edges==c,"the OHH program needs all 6 directed edges");
        const auto valid=[n=int32_t(h.atoms)](int32_t a){return a>=0 && a<n;};
        require(std::all_of(src,src+edges,valid) && std::all_of(dst,dst+edges,valid),"atom index out of range");
        const int64_t flat[]={int64_t(c)}, triple[]={int64_t(c),3};
        std::vector<int32_t> padded(3*c);
        const auto put=[&](int slot,const int32_t* from,size_t width) {
            std::fill(std::copy_n(from,width*edges,padded.begin()),padded.end(),0);
            upload(slot,padded.data(),PJRT_Buffer_Type_S32,width==3?triple:flat,width==3?2:1);
        };
        put(1,src,1); put(2,dst,1); put(3,image,3);
        std::fill(std::fill_n(padded.begin(),edges,1),padded.end(),0);
        upload(4,padded.data(),PJRT_Buffer_Type_S32,flat,1);
    }

    void launch(const gmx_nnpot_aot_step_t& s,Handle stream) {
        require(bool(resident[1]),"set_graph must come before launch");
        Current scope(cu,context);
        Pending& slot=pending[step%slots];
        retire(slot);
        try { submit(s,stream,slot); }
        catch (...) {  // nothing may still use the output when it is dropped
            cu.streamSynchronize(reinterpret_cast<Handle>(external));
            cu.streamSynchronize(stream);
            if (slot.output) drop(slot);
            throw;
        }
        ++step;
    }

private:
    void submit(const gmx_nnpot_aot_step_t& s,Handle stream,Pending& slot) {
        const auto ready=reinterpret_cast<Handle>(external);
        Handle wait=s.wait_event;
        if (!wait) {  // start after the work already queued on the caller's stream
            cu.check(cu.eventRecord(slot.begin,stream),"record coordinates");
            wait=slot.begin;
        }
        cu.check(cu.streamWaitEvent(ready,wait,0),"wait for coordinates");

        const int64_t dims[]={int64_t(h.atoms),3}, order[]={1,0};
        PJRT_Buffer_MemoryLayout layout{};
        layout.struct_size=PJRT_Buffer_MemoryLayout_STRUCT_SIZE;
        layout.type=PJRT_Buffer_MemoryLayout_Type_Tiled;
        layout.tiled.struct_size=PJRT_Buffer_MemoryLayout_Tiled_STRUCT_SIZE;
        layout.tiled.minor_to_major=order;
        layout.tiled.minor_to_major_size=2;
        ARGS(Client_CreateViewOfDeviceBuffer,v);
        v.client=session.client.get(); v.device=session.device;
        v.device_buffer_ptr=const_cast<float*>(s.positions); v.dims=dims; v.num_dims=2; v.layout=&layout;
        v.element_type=PJRT_Buffer_Type_F32; v.stream=external;
        v.on_delete_callback=[](void*,void*){};  // the plugin calls it unconditionally
        CALL(Client_CreateViewOfDeviceBuffer,v);
        Buffer view(v.buffer);

        PJRT_Buffer* inputs[6]={view.get()};
        for (int i=0;i<5;++i) inputs[i+1]=resident[i].get();
        PJRT_Buffer** in=inputs;
        PJRT_Buffer* result=nullptr;
        PJRT_Buffer** outputs=&result;
        const int64_t keep[]={0,1,2,3,4,5};
        PJRT_ExecuteOptions options{};
        options.struct_size=PJRT_ExecuteOptions_STRUCT_SIZE;
        options.non_donatable_input_indices=keep;
        options.num_non_donatable_input_indices=6;
        ARGS(LoadedExecutable_Execute,e);
        e.executable=loaded.get(); e.options=&options;
        e.num_devices=1; e.num_args=6; e.argument_lists=&in; e.output_lists=&outputs;
        CALL(LoadedExecutable_Execute,e);
        Buffer owned(result);
        ARGS(Buffer_IncreaseExternalReferenceCount,r);
        r.buffer=result;
        CALL(Buffer_IncreaseExternalReferenceCount,r);
        slot.output=owned.release();  // retire() or the destructor releases it from here on
        ARGS(Buffer_OpaqueDeviceMemoryDataPointer,p);
        p.buffer=result;
        CALL(Buffer_OpaqueDeviceMemoryDataPointer,p);
        WaitStreamArgs w{sizeof w,external,result};
        check(ext->wait_stream(&w),"wait_stream");
        cu.check(cu.eventRecord(slot.ready,ready),"record output");
        cu.check(cu.streamWaitEvent(stream,slot.ready,0),"wait for output");

        const auto from=reinterpret_cast<CudaDriver::Ptr>(p.device_memory_ptr);
        const size_t nf=3*size_t(h.atoms);
        const auto copy=[&](float* to,size_t offset,size_t count) {
            if (to) cu.check(cu.copyDtoD(reinterpret_cast<CudaDriver::Ptr>(to),from+4*offset,4*count,stream),
                             "copy output");
        };
        copy(s.energy,0,1);
        copy(s.forces,1,nf);
        if (h.strain) copy(s.strain_deriv,1+nf,9);
        cu.check(cu.eventRecord(slot.consumed,stream),"record consumer");
        if (s.signal_event) cu.check(cu.eventRecord(s.signal_event,stream),"record signal");
    }
};
} // namespace
