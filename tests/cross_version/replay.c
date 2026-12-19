/* C11 example host. The test-vector file is little endian and trusted. */
#include "nnpot.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define CHECK(test) do { if (!(test)) { fprintf(stderr,"line %d: %s: %s\n",__LINE__,#test,nnpot_error()); exit(1); } } while (0)
#define READ(ptr,count) CHECK(fread(ptr,sizeof *(ptr),count,file)==(size_t)(count))

int main(int argc,char** argv) {
    if (argc!=5) {
        fprintf(stderr,"replay PLUGIN cpu|cuda PACKAGE VECTORS\n");
        return 2;
    }
    FILE* file=fopen(argv[3],"rb");
    CHECK(file && !fseek(file,0,SEEK_END));
    long bytes=ftell(file);
    CHECK(bytes>120 && bytes<300000000);
    rewind(file);
    unsigned char* payload=malloc(bytes);
    CHECK(payload);
    READ(payload,bytes);
    fclose(file);
    const int water=!memcmp(payload,"GMXH2O01",8);
    nnpot_config cfg={sizeof cfg,NNPOT_ABI,argv[1],argv[2],payload,(size_t)bytes};
    nnpot_handle* session=NULL;
    cfg.abi++;
    CHECK(nnpot_load(&cfg,&session)==NNPOT_INVALID && !session);
    cfg.abi--;
    cfg.bytes--;
    CHECK(nnpot_load(&cfg,&session)==NNPOT_INVALID && !session);
    cfg.bytes++;
    payload[90]^=1;
    CHECK(nnpot_load(&cfg,&session)==NNPOT_INVALID && !session);
    payload[90]^=1;
    CHECK(nnpot_load(&cfg,&session)==NNPOT_OK);
    free(payload);

    file=fopen(argv[4],"rb");
    CHECK(file);
    uint32_t header[4];
    READ(header,4);
    uint32_t n=header[0],c=header[1],s=header[2],frames=header[3];
    CHECK(n && n<=1000000 && c && c<=16000000 && s<=1 && frames);
    size_t count=1+3*n+9*s;
    double *x=calloc(3*n,sizeof(double)), box[9];
    int32_t *graph=calloc(5*c,sizeof(int32_t));
    double *values=calloc(count,sizeof(double)), *ref=calloc(count,sizeof(double));
    CHECK(x && graph && values && ref);
    nnpot_frame f={sizeof f,NNPOT_ABI,n,c,0,x,box,graph,graph+c,graph+2*c};
    nnpot_output out={sizeof out,NNPOT_ABI,values,values+1,s?values+1+3*n:NULL,3*n,9*s};
    CHECK(nnpot_enqueue(session,&out)==NNPOT_INVALID);
    double worst=0, max_energy=0, max_force=0, max_strain=0;
    for (uint32_t i=0;i<frames;++i) {
        READ(&f.edges,1);
        CHECK(f.edges<=c);
        READ(x,3*n);
        READ(box,9);
        READ(graph,5*c);
        READ(ref,count);
        if (!i) {
            nnpot_frame bad=f;
            bad.edges=c+1;
            CHECK(nnpot_bind(session,&bad)==NNPOT_INVALID);
            double saved=x[0];
            x[0]=NAN;
            CHECK(nnpot_bind(session,&f)==NNPOT_INVALID);
            x[0]=saved;
            if (f.edges) {
                int32_t index=graph[0];
                graph[0]=n;
                CHECK(nnpot_bind(session,&f)==NNPOT_INVALID);
                graph[0]=index;
                bad.edges=1;
                CHECK(nnpot_bind(session,&bad)==NNPOT_INVALID);
            }
            CHECK(nnpot_bind(session,&f)==NNPOT_OK);
            out.force_count--;
            CHECK(nnpot_enqueue(session,&out)==NNPOT_INVALID);
            out.force_count++;
            CHECK(nnpot_bind(session,&f)==NNPOT_OK);
            bad.capacity=0;
            CHECK(nnpot_bind(session,&bad)==NNPOT_INVALID);
            CHECK(nnpot_enqueue(session,&out)==NNPOT_INVALID);
        }
        CHECK(nnpot_bind(session,&f)==NNPOT_OK);
        x[0]=NAN; /* the runtime must already own a copy */
        CHECK(nnpot_enqueue(session,&out)==NNPOT_OK);
        for (size_t j=0;j<count;++j) {
            double err=fabs(values[j]-ref[j]);
            double *peak=j==0?&max_energy:(j<=3*n?&max_force:&max_strain);
            *peak=fmax(*peak,err);
            // MP-small reference comes from the independent Torch implementation.
            double limit=water ? ((j>0 && j<=3*n) ? 1e-3 : 1e-4) : 1e-9+1e-11*fabs(ref[j]);
            if (!isfinite(err) || err>limit) {
                fprintf(stderr,"frame %u component %zu: %.17g vs %.17g\n",i,j,values[j],ref[j]);
                return 1;
            }
            worst=fmax(worst,err);
        }
        CHECK(nnpot_enqueue(session,&out)==NNPOT_INVALID);
    }
    CHECK(fgetc(file)==EOF && !ferror(file));
    fclose(file);
    nnpot_release(session);
    free(x); free(graph); free(ref); free(values);
    if (water) printf("MP-small OHH max_abs E=%.9g F=%.9g strain=%.9g\n",max_energy,max_force,max_strain);
    printf("PASS atoms=%u capacity=%u strain=%u frames=%u max_abs=%.9g\n",n,c,s,frames,worst);
    return 0;
}
