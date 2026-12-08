0000000000058f40 <pivco::simd::neon::dp_sweep_row_neon_general>:
   58f40:	d10203ff 	sub	sp, sp, #0x80
   58f44:	fd000be8 	str	d8, [sp, #16]
   58f48:	a9027bfd 	stp	x29, x30, [sp, #32]
   58f4c:	a9036ffc 	stp	x28, x27, [sp, #48]
   58f50:	a90467fa 	stp	x26, x25, [sp, #64]
   58f54:	a9055ff8 	stp	x24, x23, [sp, #80]
   58f58:	a90657f6 	stp	x22, x21, [sp, #96]
   58f5c:	a9074ff4 	stp	x20, x19, [sp, #112]
   58f60:	910083fd 	add	x29, sp, #0x20
   58f64:	aa0403f3 	mov	x19, x4
   58f68:	eb03009f 	cmp	x4, x3
   58f6c:	54001642 	b.cs	59234 <pivco::simd::neon::dp_sweep_row_neon_general+0x2f4>  // b.hs, b.nlast
   58f70:	91000679 	add	x25, x19, #0x1
   58f74:	aa0203f6 	mov	x22, x2
   58f78:	1e604008 	fmov	d8, d0
   58f7c:	aa0703f4 	mov	x20, x7
   58f80:	aa0603f8 	mov	x24, x6
   58f84:	aa0503f5 	mov	x21, x5
   58f88:	d37ffb22 	lsl	x2, x25, #1
   58f8c:	aa0003f7 	mov	x23, x0
   58f90:	aa1603e0 	mov	x0, x22
   58f94:	2a1f03e1 	mov	w1, wzr
   58f98:	3d8003e1 	str	q1, [sp]
   58f9c:	97fedd55 	bl	104f0 <memset@plt>
   58fa0:	3dc003f7 	ldr	q23, [sp]
   58fa4:	b4001378 	cbz	x24, 59210 <pivco::simd::neon::dp_sweep_row_neon_general+0x2d0>
   58fa8:	a9462bab 	ldp	x11, x10, [x29, #96]
   58fac:	f94047a8 	ldr	x8, [x29, #136]
   58fb0:	a94727a1 	ldp	x1, x9, [x29, #112]
   58fb4:	4e0406e0 	dup	v0.4s, v23.s[0]
   58fb8:	8b1306cf 	add	x15, x22, x19, lsl #1
   58fbc:	6f03d7e2 	mvni	v2.4s, #0x7f, msl #16
   58fc0:	8b180eac 	add	x12, x21, x24, lsl #3
   58fc4:	d37ef66d 	lsl	x13, x19, #2
   58fc8:	d10039f1 	sub	x17, x15, #0xe
   58fcc:	d1000ad2 	sub	x18, x22, #0x2
   58fd0:	d10012e2 	sub	x2, x23, #0x4
   58fd4:	52800024 	mov	w4, #0x1                   	// #1
   58fd8:	9e630161 	ucvtf	d1, x11
   58fdc:	d37ef50e 	lsl	x14, x8, #2
   58fe0:	d1001123 	sub	x3, x9, #0x4
   58fe4:	14000003 	b	58ff0 <pivco::simd::neon::dp_sweep_row_neon_general+0xb0>
   58fe8:	eb0c02bf 	cmp	x21, x12
   58fec:	54001120 	b.eq	59210 <pivco::simd::neon::dp_sweep_row_neon_general+0x2d0>  // b.none
   58ff0:	f84086a0 	ldr	x0, [x21], #8
   58ff4:	eb14001f 	cmp	x0, x20
   58ff8:	54ffff88 	b.hi	58fe8 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>  // b.pmore
   58ffc:	5100040f 	sub	w15, w0, #0x1
   59000:	9acf2086 	lsl	x6, x4, x15
   59004:	eb06027f 	cmp	x19, x6
   59008:	54ffff03 	b.cc	58fe8 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>  // b.lo, b.ul, b.last
   5900c:	eb01001f 	cmp	x0, x1
   59010:	54001202 	b.cs	59250 <pivco::simd::neon::dp_sweep_row_neon_general+0x310>  // b.hs, b.nlast
   59014:	fc607944 	ldr	d4, [x10, x0, lsl #3]
   59018:	cb00016f 	sub	x15, x11, x0
   5901c:	cb060327 	sub	x7, x25, x6
   59020:	9e6301e3 	ucvtf	d3, x15
   59024:	92400c0f 	and	x15, x0, #0xf
   59028:	1acf2085 	lsl	w5, w4, w15
   5902c:	1e632883 	fadd	d3, d4, d3
   59030:	4e020ca4 	dup	v4.8h, w5
   59034:	1e630903 	fmul	d3, d8, d3
   59038:	1e612863 	fadd	d3, d3, d1
   5903c:	1e624063 	fcvt	s3, d3
   59040:	f10020ff 	cmp	x7, #0x8
   59044:	54000623 	b.cc	59108 <pivco::simd::neon::dp_sweep_row_neon_general+0x1c8>  // b.lo, b.ul, b.last
   59048:	d100312f 	sub	x15, x9, #0xc
   5904c:	9b007dd8 	mul	x24, x14, x0
   59050:	cb0607fc 	neg	x28, x6, lsl #1
   59054:	aa1103fe 	mov	x30, x17
   59058:	cb0609fa 	sub	x26, x15, x6, lsl #2
   5905c:	d10032ef 	sub	x15, x23, #0xc
   59060:	cb0609fb 	sub	x27, x15, x6, lsl #2
   59064:	d10072ef 	sub	x15, x23, #0x1c
   59068:	8b0d0370 	add	x16, x27, x13
   5906c:	3cfc6bd3 	ldr	q19, [x30, x28]
   59070:	3dc003d4 	ldr	q20, [x30]
   59074:	d10020e7 	sub	x7, x7, #0x8
   59078:	d100837b 	sub	x27, x27, #0x20
   5907c:	ad7f9a05 	ldp	q5, q6, [x16, #-16]
   59080:	8b0d0350 	add	x16, x26, x13
   59084:	d100835a 	sub	x26, x26, #0x20
   59088:	8b180210 	add	x16, x16, x24
   5908c:	ad7fc207 	ldp	q7, q16, [x16, #-16]
   59090:	8b0d01f0 	add	x16, x15, x13
   59094:	d10081ef 	sub	x15, x15, #0x20
   59098:	4f839210 	fmul	v16.4s, v16.4s, v3.s[0]
   5909c:	ad404a11 	ldp	q17, q18, [x16]
   590a0:	6ea2e4b6 	fcmgt	v22.4s, v5.4s, v2.4s
   590a4:	4f8390e7 	fmul	v7.4s, v7.4s, v3.s[0]
   590a8:	4e30d4d0 	fadd	v16.4s, v6.4s, v16.4s
   590ac:	4e27d4a7 	fadd	v7.4s, v5.4s, v7.4s
   590b0:	6ea5e445 	fcmgt	v5.4s, v2.4s, v5.4s
   590b4:	4e30d410 	fadd	v16.4s, v0.4s, v16.4s
   590b8:	4e27d407 	fadd	v7.4s, v0.4s, v7.4s
   590bc:	4eb61ca5 	orr	v5.16b, v5.16b, v22.16b
   590c0:	6ea2e4d6 	fcmgt	v22.4s, v6.4s, v2.4s
   590c4:	6ea6e446 	fcmgt	v6.4s, v2.4s, v6.4s
   590c8:	6ea7e635 	fcmgt	v21.4s, v17.4s, v7.4s
   590cc:	4eb61cc6 	orr	v6.16b, v6.16b, v22.16b
   590d0:	4e351ca5 	and	v5.16b, v5.16b, v21.16b
   590d4:	6eb0e655 	fcmgt	v21.4s, v18.4s, v16.4s
   590d8:	4e351cc6 	and	v6.16b, v6.16b, v21.16b
   590dc:	6ee51e27 	bif	v7.16b, v17.16b, v5.16b
   590e0:	4e4618a5 	uzp1	v5.8h, v5.8h, v6.8h
   590e4:	6ee61e50 	bif	v16.16b, v18.16b, v6.16b
   590e8:	4ea41e66 	orr	v6.16b, v19.16b, v4.16b
   590ec:	4f1f54a5 	shl	v5.8h, v5.8h, #15
   590f0:	4e60a8a5 	cmlt	v5.8h, v5.8h, #0
   590f4:	ad004207 	stp	q7, q16, [x16]
   590f8:	6e741cc5 	bsl	v5.16b, v6.16b, v20.16b
   590fc:	3c9f07c5 	str	q5, [x30], #-16
   59100:	f1001cff 	cmp	x7, #0x7
   59104:	54fffb28 	b.hi	59068 <pivco::simd::neon::dp_sweep_row_neon_general+0x128>  // b.pmore
   59108:	f1000cff 	cmp	x7, #0x3
   5910c:	540003a9 	b.ls	59180 <pivco::simd::neon::dp_sweep_row_neon_general+0x240>  // b.plast
   59110:	9b087c0f 	mul	x15, x0, x8
   59114:	d10010e7 	sub	x7, x7, #0x4
   59118:	d37ef4f0 	lsl	x16, x7, #2
   5911c:	d37ff8f8 	lsl	x24, x7, #1
   59120:	8b0f092f 	add	x15, x9, x15, lsl #2
   59124:	3cf06ae5 	ldr	q5, [x23, x16]
   59128:	fc786ad0 	ldr	d16, [x22, x24]
   5912c:	3cf069e6 	ldr	q6, [x15, x16]
   59130:	8b0600ef 	add	x15, x7, x6
   59134:	d37ef5f0 	lsl	x16, x15, #2
   59138:	d37ff9ef 	lsl	x15, x15, #1
   5913c:	3cf06ae7 	ldr	q7, [x23, x16]
   59140:	fc6f6ad1 	ldr	d17, [x22, x15]
   59144:	6ea2e4b3 	fcmgt	v19.4s, v5.4s, v2.4s
   59148:	0ea41e04 	orr	v4.8b, v16.8b, v4.8b
   5914c:	4f8390c6 	fmul	v6.4s, v6.4s, v3.s[0]
   59150:	4e26d4a6 	fadd	v6.4s, v5.4s, v6.4s
   59154:	6ea5e445 	fcmgt	v5.4s, v2.4s, v5.4s
   59158:	4e26d406 	fadd	v6.4s, v0.4s, v6.4s
   5915c:	4eb31ca5 	orr	v5.16b, v5.16b, v19.16b
   59160:	6ea6e4f2 	fcmgt	v18.4s, v7.4s, v6.4s
   59164:	6e2058a5 	mvn	v5.16b, v5.16b
   59168:	4ef21ca5 	orn	v5.16b, v5.16b, v18.16b
   5916c:	0e6128b2 	xtn	v18.4h, v5.4s
   59170:	6e661ce5 	bsl	v5.16b, v7.16b, v6.16b
   59174:	2eb21e24 	bit	v4.8b, v17.8b, v18.8b
   59178:	3cb06ae5 	str	q5, [x23, x16]
   5917c:	fc2f6ac4 	str	d4, [x22, x15]
   59180:	b4fff347 	cbz	x7, 58fe8 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>
   59184:	8b0600f0 	add	x16, x7, x6
   59188:	8b070658 	add	x24, x18, x7, lsl #1
   5918c:	cb0703fb 	neg	x27, x7
   59190:	aa1f03ef 	mov	x15, xzr
   59194:	8b100646 	add	x6, x18, x16, lsl #1
   59198:	8b10085a 	add	x26, x2, x16, lsl #2
   5919c:	9b007dd0 	mul	x16, x14, x0
   591a0:	8b070a10 	add	x16, x16, x7, lsl #2
   591a4:	8b070847 	add	x7, x2, x7, lsl #2
   591a8:	8b100060 	add	x0, x3, x16
   591ac:	14000008 	b	591cc <pivco::simd::neon::dp_sweep_row_neon_general+0x28c>
   591b0:	d503201f 	nop
   591b4:	d503201f 	nop
   591b8:	d503201f 	nop
   591bc:	d503201f 	nop
   591c0:	d10005ef 	sub	x15, x15, #0x1
   591c4:	eb0f037f 	cmp	x27, x15
   591c8:	54fff100 	b.eq	58fe8 <pivco::simd::neon::dp_sweep_row_neon_general+0xa8>  // b.none
   591cc:	bc6f78e4 	ldr	s4, [x7, x15, lsl #2]
   591d0:	1e260090 	fmov	w16, s4
   591d4:	53177a10 	ubfx	w16, w16, #23, #8
   591d8:	7103fe1f 	cmp	w16, #0xff
   591dc:	54ffff22 	b.cs	591c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x280>  // b.hs, b.nlast
   591e0:	bc6f7805 	ldr	s5, [x0, x15, lsl #2]
   591e4:	1e2308a5 	fmul	s5, s5, s3
   591e8:	1e252884 	fadd	s4, s4, s5
   591ec:	bc6f7b45 	ldr	s5, [x26, x15, lsl #2]
   591f0:	1e242ae4 	fadd	s4, s23, s4
   591f4:	1e252080 	fcmp	s4, s5
   591f8:	54fffe45 	b.pl	591c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x280>  // b.nfrst
   591fc:	786f7b10 	ldrh	w16, [x24, x15, lsl #1]
   59200:	bc2f7b44 	str	s4, [x26, x15, lsl #2]
   59204:	2a050210 	orr	w16, w16, w5
   59208:	782f78d0 	strh	w16, [x6, x15, lsl #1]
   5920c:	17ffffed 	b	591c0 <pivco::simd::neon::dp_sweep_row_neon_general+0x280>
   59210:	fd400be8 	ldr	d8, [sp, #16]
   59214:	a9474ff4 	ldp	x20, x19, [sp, #112]
   59218:	a94657f6 	ldp	x22, x21, [sp, #96]
   5921c:	a9455ff8 	ldp	x24, x23, [sp, #80]
   59220:	a94467fa 	ldp	x26, x25, [sp, #64]
   59224:	a9436ffc 	ldp	x28, x27, [sp, #48]
   59228:	a9427bfd 	ldp	x29, x30, [sp, #32]
   5922c:	910203ff 	add	sp, sp, #0x80
   59230:	d65f03c0 	ret
   59234:	d0000508 	adrp	x8, fb000 <anon.4e1bb71c0ffada3e5c1b6a5e0c2885fe.1.llvm.4556006556846016210+0x3f0>
   59238:	9127c108 	add	x8, x8, #0x9f0
   5923c:	aa1f03e0 	mov	x0, xzr
   59240:	aa1303e1 	mov	x1, x19
   59244:	aa0303e2 	mov	x2, x3
   59248:	aa0803e3 	mov	x3, x8
   5924c:	97fef70b 	bl	16e78 <core::slice::index::slice_index_fail>
   59250:	d0000502 	adrp	x2, fb000 <anon.4e1bb71c0ffada3e5c1b6a5e0c2885fe.1.llvm.4556006556846016210+0x3f0>
   59254:	91282042 	add	x2, x2, #0xa08
   59258:	97fef6a1 	bl	16cdc <core::panicking::panic_bounds_check>
   5925c:	d503201f 	nop