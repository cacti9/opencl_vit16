// Complete ViT-B/16 MHA: fused QKV vs independent per-head event chains.
#define _POSIX_C_SOURCE 200809L
#define CL_TARGET_OPENCL_VERSION 120
#include <CL/cl.h>
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define D 768
#define STUDY_TOKENS 197 // Must match T in the fixed study kernels.
#define HEADS 12
#define HD 64
#define QD (3 * D)
#define HQD (3 * HD)
#define MODES 3
#define WARMUPS 100
#define GUARD 256
#define MAX_EVENTS (HEADS * 4 + 1)
#define CHECK(call) do { cl_int e_=(call); if (e_ != CL_SUCCESS) { \
    fprintf(stderr,"%s:%d: %s returned %d\n",__FILE__,__LINE__,#call,e_); goto cleanup; } } while (0)

typedef struct { cl_kernel kernel; cl_uint dims; size_t global[3], local[3]; int stage, head; } Launch;
typedef struct { cl_event event; int stage, head, queue; cl_ulong start, end; } Trace;
typedef struct { double wall, span, sum, overlap; int peak; } Sample;
typedef struct { double *qkv, *p, *z, *out; } Reference;
typedef struct {
    int tokens, padded;
    cl_device_id device;
    cl_context context;
    cl_program program, bench_program;
    cl_command_queue queue[HEADS+1];
    cl_mem x, wqkv, bqkv, wo, bo, qkv, prob;
    cl_mem hw[HEADS], hb[HEADS], hqkv[HEADS], hp[HEADS];
    cl_mem z[2], out[2];
    Launch fused[5], head[HEADS][4], head_out;
} Runtime;
static const char *names[MODES] = {"fused_qkv", "heads_one_queue", "heads_12_queues"};
static const char *stage_names[] = {"QKV", "scores", "softmax", "context", "output_projection"};

static double now_us(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC,&t)) { perror("clock_gettime"); exit(1); }
    return (double)t.tv_sec*1e6+(double)t.tv_nsec/1e3;
}
static long number(const char *s, long min, long max) {
    char *end; errno=0; long n=strtol(s,&end,10);
    return errno || end==s || *end || n<min || n>max ? -1:n;
}
static float random_float(uint32_t *s) {
    *s ^= *s<<13; *s ^= *s>>17; *s ^= *s<<5;
    return (float)(*s>>8)/16777216.0f-0.5f;
}
static char *read_source(const char *path) {
    FILE *f=fopen(path,"rb");
    if (!f) { perror(path); return NULL; }
    if (fseek(f,0,SEEK_END)) { fclose(f); return NULL; }
    long n=ftell(f);
    if (n<0 || fseek(f,0,SEEK_SET)) { fclose(f); return NULL; }
    char *s=malloc((size_t)n+1);
    if (!s) { fclose(f); return NULL; }
    size_t got=fread(s,1,(size_t)n,f); fclose(f);
    if (got!=(size_t)n) { free(s); return NULL; }
    s[got]=0; return s;
}
static int choose_device(int index, cl_device_id *device) {
    int result=-1; cl_platform_id platforms[16]; cl_uint count;
    CHECK(clGetPlatformIDs(16,platforms,&count));
    for (cl_uint p=0;p<count && p<16;++p) {
        cl_device_id devices[64]; cl_uint n=0;
        cl_int e=clGetDeviceIDs(platforms[p],CL_DEVICE_TYPE_GPU,64,devices,&n);
        if (e==CL_DEVICE_NOT_FOUND) continue;
        CHECK(e);
        for (cl_uint d=0;d<n && d<64;++d)
            if (index--==0) { *device=devices[d]; return 0; }
    }
    fprintf(stderr,"Requested GPU not found\n");
cleanup:
    return result;
}
static int make_kernel(cl_program program, Launch *l, const char *name, int stage, int head) {
    int result=-1; cl_int err;
    l->kernel=clCreateKernel(program,name,&err); CHECK(err);
    l->stage=stage; l->head=head;
    result=0;
cleanup:
    return result;
}
static int linear(Runtime *r, Launch *l, int n, cl_mem a, cl_mem w, cl_mem b, cl_mem out, int stage, int head) {
    int result=-1; cl_int m=r->tokens,k=D,nn=n;
    if (make_kernel(r->program,l,"linear_bias",stage,head)) goto cleanup;
    CHECK(clSetKernelArg(l->kernel,0,sizeof(m),&m));
    CHECK(clSetKernelArg(l->kernel,1,sizeof(k),&k));
    CHECK(clSetKernelArg(l->kernel,2,sizeof(nn),&nn));
    CHECK(clSetKernelArg(l->kernel,3,sizeof(a),&a));
    CHECK(clSetKernelArg(l->kernel,4,sizeof(w),&w));
    CHECK(clSetKernelArg(l->kernel,5,sizeof(b),&b));
    CHECK(clSetKernelArg(l->kernel,6,sizeof(out),&out));
    l->dims=2; l->local[0]=128; l->local[1]=1;
    l->global[0]=((size_t)m+31)/32*128; l->global[1]=(size_t)n/64;
    result=0;
cleanup:
    return result;
}
static int attention_kernels(Runtime *r, Launch *l, cl_mem qkv, cl_mem prob, cl_mem z, int width, int heads, int offset, int label) {
    int result=-1; cl_int t=r->tokens,stride=3*width,w=width,out_stride=D,out_offset=offset;
    int packed_head=label>=0;
    int fixed=!packed_head && t==STUDY_TOKENS && width==D && heads==HEADS && offset==0;
    cl_program program=fixed ? r->program:r->bench_program;
    cl_uint buffer_arg=fixed ? 0:3;
    if (make_kernel(program,&l[0],"scores",1,label)) goto cleanup;
    if (!fixed) {
        CHECK(clSetKernelArg(l[0].kernel,0,sizeof(t),&t));
        CHECK(clSetKernelArg(l[0].kernel,1,sizeof(stride),&stride));
        CHECK(clSetKernelArg(l[0].kernel,2,sizeof(w),&w));
    }
    CHECK(clSetKernelArg(l[0].kernel,buffer_arg,sizeof(qkv),&qkv));
    CHECK(clSetKernelArg(l[0].kernel,buffer_arg+1,sizeof(prob),&prob));
    l[0].dims=3; l[0].local[0]=128; l[0].local[1]=l[0].local[2]=1;
    l[0].global[0]=((size_t)t+31)/32*128; l[0].global[1]=((size_t)t+63)/64; l[0].global[2]=(size_t)heads;
    if (make_kernel(program,&l[1],"softmax_rows",2,label)) goto cleanup;
    if (!fixed) CHECK(clSetKernelArg(l[1].kernel,0,sizeof(t),&t));
    CHECK(clSetKernelArg(l[1].kernel,fixed ? 0:1,sizeof(prob),&prob));
    l[1].dims=1; l[1].local[0]=256; l[1].global[0]=(size_t)heads*t*256;
    // Fixed study API for T=197/all heads; runtime APIs stay in the benchmark program.
    buffer_arg=packed_head ? 5:fixed ? 0:3;
    if (make_kernel(program,&l[2],packed_head ? "context_bench":"context",3,label)) goto cleanup;
    if (!fixed) {
        CHECK(clSetKernelArg(l[2].kernel,0,sizeof(t),&t));
        CHECK(clSetKernelArg(l[2].kernel,1,sizeof(stride),&stride));
        CHECK(clSetKernelArg(l[2].kernel,2,sizeof(w),&w));
    }
    if (packed_head) {
        CHECK(clSetKernelArg(l[2].kernel,3,sizeof(out_stride),&out_stride));
        CHECK(clSetKernelArg(l[2].kernel,4,sizeof(out_offset),&out_offset));
    }
    CHECK(clSetKernelArg(l[2].kernel,buffer_arg,sizeof(qkv),&qkv));
    CHECK(clSetKernelArg(l[2].kernel,buffer_arg+1,sizeof(prob),&prob));
    CHECK(clSetKernelArg(l[2].kernel,buffer_arg+2,sizeof(z),&z));
    l[2].dims=3; l[2].local[0]=128; l[2].local[1]=l[2].local[2]=1;
    l[2].global[0]=((size_t)t+31)/32*128; l[2].global[1]=1; l[2].global[2]=(size_t)heads;
    result=0;
cleanup:
    return result;
}
static int setup(Runtime *r, const float *x, const float *wqkv, const float *bqkv, const float *wo, const float *bo) {
    int result=-1; cl_int err; char *source=NULL,*bench_source=NULL,*context_source=NULL;
    float *packed=NULL,*bias=NULL;
    r->padded=(r->tokens+31)/32*32;
    r->context=clCreateContext(NULL,1,&r->device,NULL,NULL,&err); CHECK(err);
    for (int q=0;q<=HEADS;++q) { r->queue[q]=clCreateCommandQueue(r->context,r->device,CL_QUEUE_PROFILING_ENABLE,&err); CHECK(err); }
    source=read_source("kernel.cl"); if (!source) goto cleanup;
    bench_source=read_source("kernel_runtime_bench.cl"); if (!bench_source) goto cleanup;
    context_source=read_source("kernel_context_bench.cl"); if (!context_source) goto cleanup;
    const char *study_sources[1]={source},*runtime_sources[2]={bench_source,context_source};
    // Separate programs prevent the fixed T macro from changing runtime parameters.
    for (int p=0;p<2;++p) {
        cl_program *program=p ? &r->bench_program:&r->program;
        *program=clCreateProgramWithSource(r->context,p ? 2:1,p ? runtime_sources:study_sources,NULL,&err); CHECK(err);
        err=clBuildProgram(*program,1,&r->device,"-cl-std=CL1.2",NULL,NULL);
        if (err) {
            size_t n=0; clGetProgramBuildInfo(*program,r->device,CL_PROGRAM_BUILD_LOG,0,NULL,&n);
            char *log=calloc(n+1,1);
            if (log) { clGetProgramBuildInfo(*program,r->device,CL_PROGRAM_BUILD_LOG,n,log,NULL); fprintf(stderr,"%s\n",log); free(log); }
        }
        CHECK(err);
    }
#define COPY_BUFFER(member, count, host) do { \
    r->member=clCreateBuffer(r->context,CL_MEM_READ_ONLY|CL_MEM_COPY_HOST_PTR,(size_t)(count)*sizeof(float),(void *)(host),&err); CHECK(err); } while (0)
#define WORK_BUFFER(member, count) do { \
    r->member=clCreateBuffer(r->context,CL_MEM_READ_WRITE,(size_t)(count)*sizeof(float),NULL,&err); CHECK(err); } while (0)
    COPY_BUFFER(x,(size_t)r->tokens*D,x);
    COPY_BUFFER(wqkv,(size_t)QD*D,wqkv); COPY_BUFFER(bqkv,QD,bqkv);
    COPY_BUFFER(wo,(size_t)D*D,wo); COPY_BUFFER(bo,D,bo);
    WORK_BUFFER(qkv,(size_t)r->padded*QD);
    WORK_BUFFER(prob,(size_t)HEADS*r->tokens*r->tokens+GUARD);
    for (int i=0;i<2;++i) {
        WORK_BUFFER(z[i],(size_t)r->padded*D); WORK_BUFFER(out[i],(size_t)r->padded*D);
    }
    packed=malloc((size_t)HQD*D*sizeof(float)); bias=malloc(HQD*sizeof(float));
    if (!packed || !bias) goto cleanup;
    for (int h=0;h<HEADS;++h) {
        // Repack once: [all Q,all K,all V] -> [head Q64,head K64,head V64].
        for (int role=0;role<3;++role) for (int d=0;d<HD;++d) {
            int target=role*HD+d, from=role*D+h*HD+d;
            memcpy(packed+(size_t)target*D,wqkv+(size_t)from*D,D*sizeof(float)); bias[target]=bqkv[from];
        }
        COPY_BUFFER(hw[h],(size_t)HQD*D,packed); COPY_BUFFER(hb[h],HQD,bias);
        WORK_BUFFER(hqkv[h],(size_t)r->padded*HQD);
        WORK_BUFFER(hp[h],(size_t)r->tokens*r->tokens+GUARD);
        if (linear(r,&r->head[h][0],HQD,r->x,r->hw[h],r->hb[h],r->hqkv[h],0,h)) goto cleanup;
        if (attention_kernels(r,&r->head[h][1],r->hqkv[h],r->hp[h],r->z[1],HD,1,h*HD,h)) goto cleanup;
    }
    if (linear(r,&r->fused[0],QD,r->x,r->wqkv,r->bqkv,r->qkv,0,-1)) goto cleanup;
    if (attention_kernels(r,&r->fused[1],r->qkv,r->prob,r->z[0],D,HEADS,0,-1)) goto cleanup;
    if (linear(r,&r->fused[4],D,r->z[0],r->wo,r->bo,r->out[0],4,-1)) goto cleanup;
    if (linear(r,&r->head_out,D,r->z[1],r->wo,r->bo,r->out[1],4,-1)) goto cleanup;
    for (int i=0;i<4;++i) {
        size_t max_group; cl_ulong shared;
        CHECK(clGetKernelWorkGroupInfo(r->fused[i].kernel,r->device,CL_KERNEL_WORK_GROUP_SIZE,sizeof(max_group),&max_group,NULL));
        CHECK(clGetKernelWorkGroupInfo(r->fused[i].kernel,r->device,CL_KERNEL_LOCAL_MEM_SIZE,sizeof(shared),&shared,NULL));
        printf("  %-9s max_group=%zu local_bytes=%llu\n",stage_names[i],max_group,(unsigned long long)shared);
        if (max_group<r->fused[i].local[0]) { fprintf(stderr,"Work-group size unsupported\n"); goto cleanup; }
    }
#undef COPY_BUFFER
#undef WORK_BUFFER
    result=0;
cleanup:
    free(source); free(bench_source); free(context_source); free(packed); free(bias); return result;
}
static void destroy(Runtime *r) {
    for (int q=0;q<=HEADS;++q) if (r->queue[q]) clFlush(r->queue[q]);
    for (int q=0;q<=HEADS;++q) if (r->queue[q]) clFinish(r->queue[q]);
#define RELEASE(member) do { if (r->member) clReleaseMemObject(r->member); } while (0)
    RELEASE(x); RELEASE(wqkv); RELEASE(bqkv); RELEASE(wo); RELEASE(bo); RELEASE(qkv); RELEASE(prob);
    for (int i=0;i<2;++i) { RELEASE(z[i]); RELEASE(out[i]); }
    for (int h=0;h<HEADS;++h) {
        RELEASE(hw[h]); RELEASE(hb[h]); RELEASE(hqkv[h]); RELEASE(hp[h]);
        for (int k=0;k<4;++k) if (r->head[h][k].kernel) clReleaseKernel(r->head[h][k].kernel);
    }
#undef RELEASE
    for (int k=0;k<5;++k) if (r->fused[k].kernel) clReleaseKernel(r->fused[k].kernel);
    if (r->head_out.kernel) clReleaseKernel(r->head_out.kernel);
    if (r->program) clReleaseProgram(r->program);
    if (r->bench_program) clReleaseProgram(r->bench_program);
    for (int q=0;q<=HEADS;++q) if (r->queue[q]) clReleaseCommandQueue(r->queue[q]);
    if (r->context) clReleaseContext(r->context);
}
static int enqueue(Runtime *r, Launch *l, int q, cl_uint nw, const cl_event *wait, Trace *t) {
    t->stage=l->stage; t->head=l->head; t->queue=q;
    cl_int err=clEnqueueNDRangeKernel(r->queue[q],l->kernel,l->dims,NULL,l->global,l->local,nw,wait,&t->event);
    if (err) fprintf(stderr,"Enqueue %s failed: %d\n",stage_names[l->stage],err);
    return err ? -1:0;
}
typedef struct { cl_ulong time; int delta; } Endpoint;
static int endpoint_compare(const void *a,const void *b) {
    const Endpoint *x=a,*y=b;
    if (x->time!=y->time) return (x->time>y->time)-(x->time<y->time);
    return x->delta-y->delta; // Ending at t is not concurrent with starting at t.
}
static int run(Runtime *r,int mode,Sample *sample,const char *directory) {
    int result=-1,count=0; Trace trace[MAX_EVENTS]={{0}};
    cl_event done[HEADS];
    double start=now_us();
    if (!mode) {
        for (int k=0;k<5;++k) {
            if (enqueue(r,&r->fused[k],0,k ? 1:0,k ? &trace[count-1].event:NULL,&trace[count])) goto cleanup;
            ++count;
        }
    } else {
        for (int h=0;h<HEADS;++h) {
            int q=mode==2 ? h+1:0;
            for (int k=0;k<4;++k) {
                if (enqueue(r,&r->head[h][k],q,k ? 1:0,k ? &trace[count-1].event:NULL,&trace[count])) goto cleanup;
                ++count;
            }
            done[h]=trace[count-1].event;
            CHECK(clFlush(r->queue[q]));
        }
        // The common final projection may start only after ALL heads finish.
        if (enqueue(r,&r->head_out,0,HEADS,done,&trace[count])) goto cleanup;
        ++count;
    }
    CHECK(clFlush(r->queue[0]));
    CHECK(clWaitForEvents(1,&trace[count-1].event));
    sample->wall=now_us()-start;
    cl_ulong first=~(cl_ulong)0,last=0;
    Endpoint endpoints[2*MAX_EVENTS];
    for (int i=0;i<count;++i) {
        CHECK(clGetEventProfilingInfo(trace[i].event,CL_PROFILING_COMMAND_START,sizeof(cl_ulong),&trace[i].start,NULL));
        CHECK(clGetEventProfilingInfo(trace[i].event,CL_PROFILING_COMMAND_END,sizeof(cl_ulong),&trace[i].end,NULL));
        if (trace[i].start<first) first=trace[i].start;
        if (trace[i].end>last) last=trace[i].end;
        sample->sum+=(double)(trace[i].end-trace[i].start)/1000;
        endpoints[2*i]=(Endpoint){trace[i].start,1}; endpoints[2*i+1]=(Endpoint){trace[i].end,-1};
    }
    sample->span=(double)(last-first)/1000;
    qsort(endpoints,(size_t)2*count,sizeof(*endpoints),endpoint_compare);
    int active=0; cl_ulong overlap=0;
    for (int i=0;i<2*count;++i) {
        if (i && active>=2) overlap+=endpoints[i].time-endpoints[i-1].time;
        active+=endpoints[i].delta;
        if (active>sample->peak) sample->peak=active;
    }
    sample->overlap=(double)overlap/1000;
    if (directory) {
        char path[4096]; snprintf(path,sizeof(path),"%s/%s.csv",directory,names[mode]);
        FILE *f=fopen(path,"w"); if (!f) { perror(path); goto cleanup; }
        fputs("queue,head,stage,start_us,end_us\n",f);
        for (int i=0;i<count;++i) fprintf(f,"%d,%d,%s,%.3f,%.3f\n",trace[i].queue,trace[i].head,stage_names[trace[i].stage],
                (double)(trace[i].start-first)/1000,(double)(trace[i].end-first)/1000);
        int bad=ferror(f); if (fclose(f) || bad) goto cleanup;
    }
    result=0;
cleanup:
    if (result) {
        for (int q=0;q<=HEADS;++q) clFlush(r->queue[q]);
        for (int q=0;q<=HEADS;++q) clFinish(r->queue[q]);
    }
    for (int i=0;i<count;++i) if (trace[i].event) clReleaseEvent(trace[i].event);
    return result;
}

// Independent FP64 reference: standard token-major Q/K/V and headwise softmax.
static int cpu_reference(int t,const float *x,const float *w,const float *b,const float *wo,const float *bo,Reference *r) {
    r->qkv=malloc((size_t)t*QD*sizeof(double)); r->p=malloc((size_t)HEADS*t*t*sizeof(double));
    r->z=malloc((size_t)t*D*sizeof(double)); r->out=malloc((size_t)t*D*sizeof(double));
    if (!r->qkv || !r->p || !r->z || !r->out) return -1;
    for (int row=0;row<t;++row) for (int col=0;col<QD;++col) {
        double sum=0;
        for (int k=0;k<D;++k) sum+=(double)x[(size_t)row*D+k]*w[(size_t)col*D+k];
        r->qkv[(size_t)row*QD+col]=sum+b[col];
    }
    for (int h=0;h<HEADS;++h) for (int row=0;row<t;++row) {
        double maximum=-INFINITY;
        for (int key=0;key<t;++key) {
            double sum=0;
            for (int d=0;d<HD;++d)
                sum+=r->qkv[(size_t)row*QD+h*HD+d]*r->qkv[(size_t)key*QD+D+h*HD+d];
            double v=sum*0.125; r->p[((size_t)h*t+row)*t+key]=v;
            if (v>maximum) maximum=v;
        }
        double denominator=0;
        for (int key=0;key<t;++key) {
            size_t i=((size_t)h*t+row)*t+key;
            r->p[i]=exp(r->p[i]-maximum); denominator+=r->p[i];
        }
        for (int key=0;key<t;++key) r->p[((size_t)h*t+row)*t+key]/=denominator;
        for (int d=0;d<HD;++d) {
            double sum=0;
            for (int key=0;key<t;++key)
                sum+=r->p[((size_t)h*t+row)*t+key]*r->qkv[(size_t)key*QD+2*D+h*HD+d];
            r->z[(size_t)row*D+h*HD+d]=sum;
        }
    }
    for (int row=0;row<t;++row) for (int col=0;col<D;++col) {
        double sum=0;
        for (int k=0;k<D;++k) sum+=r->z[(size_t)row*D+k]*wo[(size_t)col*D+k];
        r->out[(size_t)row*D+col]=sum+bo[col];
    }
    return 0;
}
static int compare_value(float got,double expected,double *maximum,const char *stage,size_t index) {
    double diff=fabs((double)got-expected);
    if (!isfinite(got) || diff>2e-5+2e-4*fabs(expected)) {
        fprintf(stderr,"%s mismatch at %zu: %.9g vs %.12g (diff %g)\n",stage,index,got,expected,diff); return -1;
    }
    if (diff>*maximum) *maximum=diff;
    return 0;
}
static int fill(Runtime *r,cl_mem buffer,size_t count) {
    const cl_uint nan=0x7fc00000u;
    return clEnqueueFillBuffer(r->queue[0],buffer,&nan,sizeof(nan),0,count*sizeof(float),0,NULL,NULL);
}
static int clear_work(Runtime *r,int mode) {
    int result=-1; size_t rows=(size_t)r->padded,ss=(size_t)r->tokens*r->tokens;
    if (!mode) {
        CHECK(fill(r,r->qkv,rows*QD)); CHECK(fill(r,r->prob,HEADS*ss+GUARD));
    } else for (int h=0;h<HEADS;++h) {
        CHECK(fill(r,r->hqkv[h],rows*HQD)); CHECK(fill(r,r->hp[h],ss+GUARD));
    }
    CHECK(fill(r,r->z[!!mode],rows*D)); CHECK(fill(r,r->out[!!mode],rows*D));
    CHECK(clFinish(r->queue[0])); result=0;
cleanup:
    return result;
}
static int check_tail(const float *a,size_t from,size_t end,const char *name) {
    for (size_t i=from;i<end;++i) if (!isnan(a[i])) { fprintf(stderr,"%s overwrote guard at %zu\n",name,i); return -1; }
    return 0;
}
static int validate(Runtime *r,int mode,const Reference *ref,const float *baseline) {
    int result=-1,t=r->tokens; size_t ss=(size_t)t*t,rows=(size_t)r->padded;
    size_t max_count=rows*QD;
    if (HEADS*ss+GUARD>max_count) max_count=HEADS*ss+GUARD;
    float *a=malloc(max_count*sizeof(float));
    if (!a) goto cleanup;
    double errors[4]={0};
    if (!mode) {
        CHECK(clEnqueueReadBuffer(r->queue[0],r->qkv,CL_TRUE,0,rows*QD*sizeof(float),a,0,NULL,NULL));
        for (size_t i=0;i<(size_t)t*QD;++i) if (compare_value(a[i],ref->qkv[i],&errors[0],"QKV",i)) goto cleanup;
        if (check_tail(a,(size_t)t*QD,rows*QD,"QKV")) goto cleanup;
        CHECK(clEnqueueReadBuffer(r->queue[0],r->prob,CL_TRUE,0,(HEADS*ss+GUARD)*sizeof(float),a,0,NULL,NULL));
        for (size_t i=0;i<HEADS*ss;++i) if (compare_value(a[i],ref->p[i],&errors[1],"probabilities",i)) goto cleanup;
        if (check_tail(a,HEADS*ss,HEADS*ss+GUARD,"probabilities")) goto cleanup;
    } else for (int h=0;h<HEADS;++h) {
        CHECK(clEnqueueReadBuffer(r->queue[0],r->hqkv[h],CL_TRUE,0,rows*HQD*sizeof(float),a,0,NULL,NULL));
        for (int row=0;row<t;++row) for (int role=0;role<3;++role) for (int d=0;d<HD;++d) {
            size_t i=(size_t)row*HQD+role*HD+d,j=(size_t)row*QD+role*D+h*HD+d;
            if (compare_value(a[i],ref->qkv[j],&errors[0],"head QKV",j)) goto cleanup;
        }
        if (check_tail(a,(size_t)t*HQD,rows*HQD,"head QKV")) goto cleanup;
        CHECK(clEnqueueReadBuffer(r->queue[0],r->hp[h],CL_TRUE,0,(ss+GUARD)*sizeof(float),a,0,NULL,NULL));
        for (size_t i=0;i<ss;++i) if (compare_value(a[i],ref->p[(size_t)h*ss+i],&errors[1],"head probabilities",i)) goto cleanup;
        if (check_tail(a,ss,ss+GUARD,"head probabilities")) goto cleanup;
    }
    CHECK(clEnqueueReadBuffer(r->queue[0],r->z[!!mode],CL_TRUE,0,rows*D*sizeof(float),a,0,NULL,NULL));
    for (size_t i=0;i<(size_t)t*D;++i) if (compare_value(a[i],ref->z[i],&errors[2],"context",i)) goto cleanup;
    if (check_tail(a,(size_t)t*D,rows*D,"context")) goto cleanup;
    CHECK(clEnqueueReadBuffer(r->queue[0],r->out[!!mode],CL_TRUE,0,rows*D*sizeof(float),a,0,NULL,NULL));
    double pair_diff=0;
    for (size_t i=0;i<(size_t)t*D;++i) {
        if (compare_value(a[i],ref->out[i],&errors[3],"output",i)) goto cleanup;
        if (baseline) {
            double diff=fabs((double)a[i]-baseline[i]);
            if (diff>pair_diff) pair_diff=diff;
            if (diff>1e-5*(1+fabs(baseline[i]))) { fprintf(stderr,"Schedules disagree at %zu\n",i); goto cleanup; }
        }
    }
    if (check_tail(a,(size_t)t*D,rows*D,"output")) goto cleanup;
    printf("  %-18s CPU max errors: QKV=%g P=%g Z=%g output=%g; pair_diff=%g; guards OK\n",names[mode],errors[0],errors[1],errors[2],errors[3],pair_diff);
    result=0;
cleanup:
    free(a); return result;
}
static int double_compare(const void *a,const void *b) {
    double x=*(const double *)a,y=*(const double *)b; return (x>y)-(x<y);
}
int main(int argc,char **argv) {
    long gpu=argc>1 ? number(argv[1],0,63):0;
    long runs=argc>2 ? number(argv[2],10,10000):1000;
    long tokens=argc>3 ? number(argv[3],1,1024):197;
    const char *directory=argc>4 ? argv[4]:NULL;
    if (argc>5 || gpu<0 || runs<0 || tokens<0) {
        fprintf(stderr,"Usage: %s [GPU index] [runs:10..10000] [tokens:1..1024] [existing artifact directory]\n",argv[0]); return 1;
    }
    int result=1; Runtime r={.tokens=(int)tokens}; Reference ref={0};
    float *x=NULL,*w=NULL,*b=NULL,*wo=NULL,*bo=NULL,*baseline=NULL;
    Sample *samples=NULL; double *values=NULL; FILE *summary=NULL,*raw=NULL;
    if (choose_device((int)gpu,&r.device)) goto cleanup;
    char device_name[256],driver[256];
    CHECK(clGetDeviceInfo(r.device,CL_DEVICE_NAME,sizeof(device_name),device_name,NULL));
    CHECK(clGetDeviceInfo(r.device,CL_DRIVER_VERSION,sizeof(driver),driver,NULL));
    printf("GPU %ld: %s | driver %s\nT=%ld D=768 heads=12 head_dim=64; warmups=%d runs=%ld\n",gpu,device_name,driver,tokens,WARMUPS,runs);
    puts("Complete MHA including output projection; resident input/weights; no transfers in timing, no fast-math.");
    puts("fused: 5 launches; each head schedule: 49 launches. Weight repacking is setup-only."); fflush(stdout);
    x=malloc((size_t)tokens*D*sizeof(float)); w=malloc((size_t)QD*D*sizeof(float)); b=malloc(QD*sizeof(float));
    wo=malloc((size_t)D*D*sizeof(float)); bo=malloc(D*sizeof(float)); baseline=malloc((size_t)tokens*D*sizeof(float));
    samples=calloc((size_t)MODES*runs,sizeof(*samples)); values=malloc((size_t)runs*sizeof(double));
    if (!x || !w || !b || !wo || !bo || !baseline || !samples || !values) goto cleanup;
    uint32_t state=123456789;
    for (size_t i=0;i<(size_t)tokens*D;++i) x[i]=random_float(&state)*2;
    for (size_t i=0;i<(size_t)QD*D;++i) w[i]=random_float(&state)*0.125f;
    for (int i=0;i<QD;++i) b[i]=random_float(&state)*0.04f;
    for (size_t i=0;i<(size_t)D*D;++i) wo[i]=random_float(&state)*0.125f;
    for (int i=0;i<D;++i) bo[i]=random_float(&state)*0.04f;
    if (setup(&r,x,w,b,wo,bo)) goto cleanup;
    puts("Computing independent FP64 CPU reference..."); fflush(stdout);
    if (cpu_reference(r.tokens,x,w,b,wo,bo,&ref)) goto cleanup;
    for (int mode=0;mode<MODES;++mode) {
        if (clear_work(&r,mode)) goto cleanup;
        Sample s={0}; if (run(&r,mode,&s,directory)) goto cleanup;
        if (validate(&r,mode,&ref,mode ? baseline:NULL)) goto cleanup;
        if (!mode) CHECK(clEnqueueReadBuffer(r.queue[0],r.out[0],CL_TRUE,0,(size_t)tokens*D*sizeof(float),baseline,0,NULL,NULL));
    }
    for (int warm=0;warm<WARMUPS;++warm) for (int mode=0;mode<MODES;++mode) {
        Sample s={0}; if (run(&r,mode,&s,NULL)) goto cleanup;
    }
    for (long iteration=0;iteration<runs;++iteration)
        for (int position=0;position<MODES;++position) {
            int mode=(int)((iteration+(iteration%2 ? MODES-1-position:position))%MODES);
            if (run(&r,mode,&samples[(size_t)mode*runs+iteration],iteration==0 ? directory:NULL)) goto cleanup;
        }
    // Refresh and verify every intermediate and output after the timed runs.
    for (int mode=0;mode<MODES;++mode) {
        if (clear_work(&r,mode)) goto cleanup;
        Sample s={0}; if (run(&r,mode,&s,NULL)) goto cleanup;
        if (validate(&r,mode,&ref,baseline)) goto cleanup;
    }
    if (directory) {
        char path[4096]; snprintf(path,sizeof(path),"%s/summary.csv",directory); summary=fopen(path,"w");
        snprintf(path,sizeof(path),"%s/samples.csv",directory); raw=fopen(path,"w");
        if (!summary || !raw) { perror("artifact directory"); goto cleanup; }
        fputs("case,wall_us,wall_p10_us,wall_p90_us,gpu_span_us,kernel_sum_us,concurrent_us,peak_kernels\n",summary);
        fputs("case,iteration,wall_us,gpu_span_us,kernel_sum_us,concurrent_us,peak_kernels\n",raw);
    }
    puts("\nComplete attention medians (us):");
    puts("case                   wall       p10       p90   GPUspan    kernel_sum   concurrent   peak");
    double wall[MODES];
    for (int mode=0;mode<MODES;++mode) {
        double medians[5],p10=0,p90=0;
        for (int metric=0;metric<5;++metric) {
            for (long i=0;i<runs;++i) {
                Sample *s=&samples[(size_t)mode*runs+i];
                const double fields[]={s->wall,s->span,s->sum,s->overlap,(double)s->peak}; values[i]=fields[metric];
            }
            qsort(values,(size_t)runs,sizeof(double),double_compare);
            medians[metric]=(values[(runs-1)/2]+values[runs/2])/2;
            if (!metric) { p10=values[runs/10]; p90=values[runs*9/10]; }
        }
        wall[mode]=medians[0];
        printf("%-18s %9.3f %9.3f %9.3f %9.3f %12.3f %12.3f %6.1f\n",names[mode],medians[0],p10,p90,medians[1],medians[2],medians[3],medians[4]);
        if (summary) fprintf(summary,"%s,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%.1f\n",names[mode],medians[0],p10,p90,medians[1],medians[2],medians[3],medians[4]);
        if (raw) for (long i=0;i<runs;++i) {
            Sample *s=&samples[(size_t)mode*runs+i];
            fprintf(raw,"%s,%ld,%.3f,%.3f,%.3f,%.3f,%d\n",names[mode],i,s->wall,s->span,s->sum,s->overlap,s->peak);
        }
    }
    printf("Fused vs 12 independent queues: %.3fx wall-time speedup; serial-head control: %.3fx.\n",wall[2]/wall[0],wall[1]/wall[0]);
    result=0;
cleanup:
    if (summary && fclose(summary)) result=1;
    if (raw && fclose(raw)) result=1;
    destroy(&r);
    free(x); free(w); free(b); free(wo); free(bo); free(baseline); free(samples); free(values);
    free(ref.qkv); free(ref.p); free(ref.z); free(ref.out);
    return result;
}
