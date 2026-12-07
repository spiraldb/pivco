#include <stdio.h>
#include <stdlib.h>
#include <stddef.h>
size_t c_ref_bound(size_t);
int c_ref_encode(const unsigned char*,size_t,unsigned char*,size_t*,int,int);
int main(int argc,char**argv){
 if(argc!=5)return 1;FILE*f=fopen(argv[1],"rb");if(!f)return 2;
 fseek(f,0,SEEK_END);size_t n=ftell(f);rewind(f);
 unsigned char*in=malloc(n);if(fread(in,1,n,f)!=n)return 3;fclose(f);
 size_t out_n=c_ref_bound(n);unsigned char*out=malloc(out_n);
 if(c_ref_encode(in,n,out,&out_n,atoi(argv[3]),atoi(argv[4])))return 4;
 f=fopen(argv[2],"wb");if(!f)return 5;if(fwrite(out,1,out_n,f)!=out_n)return 6;fclose(f);free(in);free(out);return 0;
}
