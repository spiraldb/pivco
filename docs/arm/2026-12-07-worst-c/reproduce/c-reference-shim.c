#include "pivco_huffman.h"
#include "pivcohuf_file.h"
#include "pivco_prims.h"
size_t c_ref_bound(size_t n) { return pivcohuf_compress_bound(n); }
int c_ref_encode(const unsigned char *src, size_t n, unsigned char *dst, size_t *out_len, int pha, int effort) {
    pivco_cfg_t cfg = pivco_cfg_default;
    cfg.fse_enabled = pha;
    cfg.effort = effort;
    return pivcohuf_compress_cfg(src,n,dst,out_len,&cfg,32768,NULL);
}
int c_ref_decode(const unsigned char *src, size_t n, unsigned char *dst, size_t *out_len) {
    return pivcohuf_decompress(src,n,dst,out_len);
}
const char *c_ref_prims(void) { return pivco_prims_name(); }
