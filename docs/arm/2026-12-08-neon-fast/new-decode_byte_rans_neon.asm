
/dev/shm/pivco-neon-target/bin/major12-neon:     file format elf64-littleaarch64


Disassembly of section .text:

0000000000059960 <pivco::simd::neon::decode_byte_rans_neon>:
   59960:	d10643ff 	sub	sp, sp, #0x190
   59964:	a9137bfd 	stp	x29, x30, [sp, #304]
   59968:	a9146ffc 	stp	x28, x27, [sp, #320]
   5996c:	a91567fa 	stp	x26, x25, [sp, #336]
   59970:	a9165ff8 	stp	x24, x23, [sp, #352]
   59974:	a91757f6 	stp	x22, x21, [sp, #368]
   59978:	a9184ff4 	stp	x20, x19, [sp, #384]
   5997c:	9104c3fd 	add	x29, sp, #0x130
   59980:	ad406818 	ldp	q24, q26, [x0]
   59984:	ad41641b 	ldp	q27, q25, [x0, #32]
   59988:	ad420803 	ldp	q3, q2, [x0, #64]
   5998c:	f90007e0 	str	x0, [sp, #8]
   59990:	ad430001 	ldp	q1, q0, [x0, #96]
   59994:	b4006467 	cbz	x7, 5a620 <pivco::simd::neon::decode_byte_rans_neon+0xcc0>
   59998:	4e040cbc 	dup	v28.4s, w5
   5999c:	4f00c4fd 	movi	v29.4s, #0x7, msl #8
   599a0:	4f00061e 	movi	v30.4s, #0x10
   599a4:	9000037c 	adrp	x28, c5000 <anon.f2e9aaefc26510688a28b4f221eb6628.82.llvm.160442065659154527+0x3c63>
   599a8:	b200c3f2 	mov	x18, #0x101010101010101     	// #72340172838076673
   599ac:	f00003b6 	adrp	x22, d0000 <algoTime+0x480>
   599b0:	910482d6 	add	x22, x22, #0x120
   599b4:	4e010c9f 	dup	v31.16b, w4
   599b8:	aa0603f8 	mov	x24, x6
   599bc:	2a0503f5 	mov	w21, w5
   599c0:	aa0303fa 	mov	x26, x3
   599c4:	aa0203f4 	mov	x20, x2
   599c8:	aa0103f9 	mov	x25, x1
   599cc:	aa1f03f7 	mov	x23, xzr
   599d0:	aa1f03fb 	mov	x27, xzr
   599d4:	aa0703f3 	mov	x19, x7
   599d8:	ad00f3ff 	stp	q31, q28, [sp, #16]
   599dc:	140000b8 	b	59cbc <pivco::simd::neon::decode_byte_rans_neon+0x35c>
   599e0:	4e051884 	uzp1	v4.16b, v4.16b, v5.16b
   599e4:	6eb83785 	cmhi	v5.4s, v28.4s, v24.4s
   599e8:	6eba3786 	cmhi	v6.4s, v28.4s, v26.4s
   599ec:	6ebb3787 	cmhi	v7.4s, v28.4s, v27.4s
   599f0:	d37ffb6f 	lsl	x15, x27, #1
   599f4:	6eb93790 	cmhi	v16.4s, v28.4s, v25.4s
   599f8:	6e3f1c84 	eor	v4.16b, v4.16b, v31.16b
   599fc:	4e5018f1 	uzp1	v17.8h, v7.8h, v16.8h
   59a00:	3d800304 	str	q4, [x24]
   59a04:	4e4618a4 	uzp1	v4.8h, v5.8h, v6.8h
   59a08:	4e3e1ca5 	and	v5.16b, v5.16b, v30.16b
   59a0c:	4e3e1cc6 	and	v6.16b, v6.16b, v30.16b
   59a10:	4e111891 	uzp1	v17.16b, v4.16b, v17.16b
   59a14:	3dc09784 	ldr	q4, [x28, #592]
   59a18:	6ea54705 	ushl	v5.4s, v24.4s, v5.4s
   59a1c:	6ea64746 	ushl	v6.4s, v26.4s, v6.4s
   59a20:	4e241e31 	and	v17.16b, v17.16b, v4.16b
   59a24:	4e31be31 	addp	v17.16b, v17.16b, v17.16b
   59a28:	4e31be31 	addp	v17.16b, v17.16b, v17.16b
   59a2c:	9e66022a 	fmov	x10, d17
   59a30:	0e205a32 	cnt	v18.8b, v17.8b
   59a34:	fc6f6a91 	ldr	d17, [x20, x15]
   59a38:	92400d4e 	and	x14, x10, #0xf
   59a3c:	9e66024d 	fmov	x13, d18
   59a40:	3cee7ad2 	ldr	q18, [x22, x14, lsl #4]
   59a44:	d3482d4e 	ubfx	x14, x10, #8, #4
   59a48:	9b127dad 	mul	x13, x13, x18
   59a4c:	8b2d036f 	add	x15, x27, w13, uxtb
   59a50:	d37ff9ef 	lsl	x15, x15, #1
   59a54:	4e120231 	tbl	v17.16b, {v17.16b}, v18.16b
   59a58:	4eb11cb8 	orr	v24.16b, v5.16b, v17.16b
   59a5c:	fc6f6a85 	ldr	d5, [x20, x15]
   59a60:	3cee7ad1 	ldr	q17, [x22, x14, lsl #4]
   59a64:	d348fdaf 	lsr	x15, x13, #8
   59a68:	d3504d4e 	ubfx	x14, x10, #16, #4
   59a6c:	d3586d4a 	ubfx	x10, x10, #24, #4
   59a70:	8b2f036f 	add	x15, x27, w15, uxtb
   59a74:	d37ff9ef 	lsl	x15, x15, #1
   59a78:	4e1100a5 	tbl	v5.16b, {v5.16b}, v17.16b
   59a7c:	4ea51cda 	orr	v26.16b, v6.16b, v5.16b
   59a80:	3cee7ac6 	ldr	q6, [x22, x14, lsl #4]
   59a84:	fc6f6a85 	ldr	d5, [x20, x15]
   59a88:	d350fdae 	lsr	x14, x13, #16
   59a8c:	d360a98f 	ubfx	x15, x12, #32, #11
   59a90:	9240298c 	and	x12, x12, #0x7ff
   59a94:	8b2e036e 	add	x14, x27, w14, uxtb
   59a98:	8b0c0b2c 	add	x12, x25, x12, lsl #2
   59a9c:	8b0f0b2f 	add	x15, x25, x15, lsl #2
   59aa0:	d37ff9ce 	lsl	x14, x14, #1
   59aa4:	4e0600a5 	tbl	v5.16b, {v5.16b}, v6.16b
   59aa8:	4e3e1ce6 	and	v6.16b, v7.16b, v30.16b
   59aac:	6ea64766 	ushl	v6.4s, v27.4s, v6.4s
   59ab0:	4ea51cdb 	orr	v27.16b, v6.16b, v5.16b
   59ab4:	fc6e6a86 	ldr	d6, [x20, x14]
   59ab8:	3cea7ac5 	ldr	q5, [x22, x10, lsl #4]
   59abc:	d358fdaa 	lsr	x10, x13, #24
   59ac0:	9e66006d 	fmov	x13, d3
   59ac4:	8b2a036a 	add	x10, x27, w10, uxtb
   59ac8:	d360a9ae 	ubfx	x14, x13, #32, #11
   59acc:	924029ad 	and	x13, x13, #0x7ff
   59ad0:	8b0e0b2e 	add	x14, x25, x14, lsl #2
   59ad4:	4e0500c5 	tbl	v5.16b, {v6.16b}, v5.16b
   59ad8:	4e3e1e06 	and	v6.16b, v16.16b, v30.16b
   59adc:	6ea64726 	ushl	v6.4s, v25.4s, v6.4s
   59ae0:	4ea51cd9 	orr	v25.16b, v6.16b, v5.16b
   59ae4:	bc6d7b25 	ldr	s5, [x25, x13, lsl #2]
   59ae8:	0d4091c5 	ld1	{v5.s}[1], [x14]
   59aec:	d360a96e 	ubfx	x14, x11, #32, #11
   59af0:	9240296b 	and	x11, x11, #0x7ff
   59af4:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59af8:	8b0e0b2e 	add	x14, x25, x14, lsl #2
   59afc:	4d408185 	ld1	{v5.s}[2], [x12]
   59b00:	9e66004c 	fmov	x12, d2
   59b04:	d360a98d 	ubfx	x13, x12, #32, #11
   59b08:	9240298c 	and	x12, x12, #0x7ff
   59b0c:	bc6c7b27 	ldr	s7, [x25, x12, lsl #2]
   59b10:	8b0d0b2d 	add	x13, x25, x13, lsl #2
   59b14:	4d4091e5 	ld1	{v5.s}[3], [x15]
   59b18:	0d4091a7 	ld1	{v7.s}[1], [x13]
   59b1c:	d360a92d 	ubfx	x13, x9, #32, #11
   59b20:	92402929 	and	x9, x9, #0x7ff
   59b24:	8b090b29 	add	x9, x25, x9, lsl #2
   59b28:	6f3804a3 	ushr	v3.4s, v5.4s, #8
   59b2c:	6f2d04a6 	ushr	v6.4s, v5.4s, #19
   59b30:	4d408167 	ld1	{v7.s}[2], [x11]
   59b34:	4e3d1c63 	and	v3.16b, v3.16b, v29.16b
   59b38:	9e66002b 	fmov	x11, d1
   59b3c:	4eb694c3 	mla	v3.4s, v6.4s, v22.4s
   59b40:	d360a96c 	ubfx	x12, x11, #32, #11
   59b44:	9240296b 	and	x11, x11, #0x7ff
   59b48:	8b0c0b2c 	add	x12, x25, x12, lsl #2
   59b4c:	4d4091c7 	ld1	{v7.s}[3], [x14]
   59b50:	6f3804e2 	ushr	v2.4s, v7.4s, #8
   59b54:	6f2d04e6 	ushr	v6.4s, v7.4s, #19
   59b58:	4e4718a5 	uzp1	v5.8h, v5.8h, v7.8h
   59b5c:	4e3d1c42 	and	v2.16b, v2.16b, v29.16b
   59b60:	4eb594c2 	mla	v2.4s, v6.4s, v21.4s
   59b64:	bc6b7b26 	ldr	s6, [x25, x11, lsl #2]
   59b68:	0d409186 	ld1	{v6.s}[1], [x12]
   59b6c:	d360a90c 	ubfx	x12, x8, #32, #11
   59b70:	92402908 	and	x8, x8, #0x7ff
   59b74:	8b080b28 	add	x8, x25, x8, lsl #2
   59b78:	8b0c0b2c 	add	x12, x25, x12, lsl #2
   59b7c:	4d408126 	ld1	{v6.s}[2], [x9]
   59b80:	8b0d0b29 	add	x9, x25, x13, lsl #2
   59b84:	4d409126 	ld1	{v6.s}[3], [x9]
   59b88:	9e660009 	fmov	x9, d0
   59b8c:	d360a92b 	ubfx	x11, x9, #32, #11
   59b90:	92402929 	and	x9, x9, #0x7ff
   59b94:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59b98:	6f3804c1 	ushr	v1.4s, v6.4s, #8
   59b9c:	6f2d04d0 	ushr	v16.4s, v6.4s, #19
   59ba0:	4e3d1c21 	and	v1.16b, v1.16b, v29.16b
   59ba4:	4eb49601 	mla	v1.4s, v16.4s, v20.4s
   59ba8:	bc697b30 	ldr	s16, [x25, x9, lsl #2]
   59bac:	6ea13787 	cmhi	v7.4s, v28.4s, v1.4s
   59bb0:	0d409170 	ld1	{v16.s}[1], [x11]
   59bb4:	4d408110 	ld1	{v16.s}[2], [x8]
   59bb8:	4d409190 	ld1	{v16.s}[3], [x12]
   59bbc:	d37ff94c 	lsl	x12, x10, #1
   59bc0:	6f380600 	ushr	v0.4s, v16.4s, #8
   59bc4:	6f2d0611 	ushr	v17.4s, v16.4s, #19
   59bc8:	4e5018c6 	uzp1	v6.8h, v6.8h, v16.8h
   59bcc:	4e3d1c00 	and	v0.16b, v0.16b, v29.16b
   59bd0:	4e0618a5 	uzp1	v5.16b, v5.16b, v6.16b
   59bd4:	6ea23786 	cmhi	v6.4s, v28.4s, v2.4s
   59bd8:	4eb39620 	mla	v0.4s, v17.4s, v19.4s
   59bdc:	6e3f1ca5 	eor	v5.16b, v5.16b, v31.16b
   59be0:	3d800705 	str	q5, [x24, #16]
   59be4:	6ea33785 	cmhi	v5.4s, v28.4s, v3.4s
   59be8:	6ea03790 	cmhi	v16.4s, v28.4s, v0.4s
   59bec:	4e4618b1 	uzp1	v17.8h, v5.8h, v6.8h
   59bf0:	4e3e1ca5 	and	v5.16b, v5.16b, v30.16b
   59bf4:	4e5018f2 	uzp1	v18.8h, v7.8h, v16.8h
   59bf8:	6ea54463 	ushl	v3.4s, v3.4s, v5.4s
   59bfc:	4e121a31 	uzp1	v17.16b, v17.16b, v18.16b
   59c00:	4e241e24 	and	v4.16b, v17.16b, v4.16b
   59c04:	4e24bc84 	addp	v4.16b, v4.16b, v4.16b
   59c08:	4e24bc84 	addp	v4.16b, v4.16b, v4.16b
   59c0c:	9e660088 	fmov	x8, d4
   59c10:	0e205891 	cnt	v17.8b, v4.8b
   59c14:	fc6c6a84 	ldr	d4, [x20, x12]
   59c18:	92400d0b 	and	x11, x8, #0xf
   59c1c:	9e660229 	fmov	x9, d17
   59c20:	3ceb7ad1 	ldr	q17, [x22, x11, lsl #4]
   59c24:	d3482d0b 	ubfx	x11, x8, #8, #4
   59c28:	9b127d29 	mul	x9, x9, x18
   59c2c:	3ceb7ac5 	ldr	q5, [x22, x11, lsl #4]
   59c30:	d3504d0b 	ubfx	x11, x8, #16, #4
   59c34:	d3586d08 	ubfx	x8, x8, #24, #4
   59c38:	8b29014c 	add	x12, x10, w9, uxtb
   59c3c:	d37ff98c 	lsl	x12, x12, #1
   59c40:	4e110084 	tbl	v4.16b, {v4.16b}, v17.16b
   59c44:	4ea41c63 	orr	v3.16b, v3.16b, v4.16b
   59c48:	fc6c6a84 	ldr	d4, [x20, x12]
   59c4c:	d348fd2c 	lsr	x12, x9, #8
   59c50:	8b2c014c 	add	x12, x10, w12, uxtb
   59c54:	d37ff98c 	lsl	x12, x12, #1
   59c58:	4e050084 	tbl	v4.16b, {v4.16b}, v5.16b
   59c5c:	4e3e1cc5 	and	v5.16b, v6.16b, v30.16b
   59c60:	6ea54442 	ushl	v2.4s, v2.4s, v5.4s
   59c64:	fc6c6a85 	ldr	d5, [x20, x12]
   59c68:	4ea41c42 	orr	v2.16b, v2.16b, v4.16b
   59c6c:	3ceb7ac4 	ldr	q4, [x22, x11, lsl #4]
   59c70:	d350fd2b 	lsr	x11, x9, #16
   59c74:	8b2b014b 	add	x11, x10, w11, uxtb
   59c78:	d37ff96b 	lsl	x11, x11, #1
   59c7c:	4e0400a4 	tbl	v4.16b, {v5.16b}, v4.16b
   59c80:	4e3e1ce5 	and	v5.16b, v7.16b, v30.16b
   59c84:	6ea54421 	ushl	v1.4s, v1.4s, v5.4s
   59c88:	3ce87ac5 	ldr	q5, [x22, x8, lsl #4]
   59c8c:	d358fd28 	lsr	x8, x9, #24
   59c90:	8b28015b 	add	x27, x10, w8, uxtb
   59c94:	4ea41c21 	orr	v1.16b, v1.16b, v4.16b
   59c98:	fc6b6a84 	ldr	d4, [x20, x11]
   59c9c:	4e050084 	tbl	v4.16b, {v4.16b}, v5.16b
   59ca0:	4e3e1e05 	and	v5.16b, v16.16b, v30.16b
   59ca4:	6ea54400 	ushl	v0.4s, v0.4s, v5.4s
   59ca8:	4ea41c00 	orr	v0.16b, v0.16b, v4.16b
   59cac:	91008318 	add	x24, x24, #0x20
   59cb0:	d1008273 	sub	x19, x19, #0x20
   59cb4:	eb0702ff 	cmp	x23, x7
   59cb8:	54004b62 	b.cs	5a624 <pivco::simd::neon::decode_byte_rans_neon+0xcc4>  // b.hs, b.nlast
   59cbc:	4e183f08 	mov	x8, v24.d[1]
   59cc0:	6f350706 	ushr	v6.4s, v24.4s, #11
   59cc4:	6f350476 	ushr	v22.4s, v3.4s, #11
   59cc8:	6f350455 	ushr	v21.4s, v2.4s, #11
   59ccc:	910082f7 	add	x23, x23, #0x20
   59cd0:	9e660309 	fmov	x9, d24
   59cd4:	6f350434 	ushr	v20.4s, v1.4s, #11
   59cd8:	9100836f 	add	x15, x27, #0x20
   59cdc:	d360a92a 	ubfx	x10, x9, #32, #11
   59ce0:	92402929 	and	x9, x9, #0x7ff
   59ce4:	d360a90b 	ubfx	x11, x8, #32, #11
   59ce8:	92402908 	and	x8, x8, #0x7ff
   59cec:	4e183c6c 	mov	x12, v3.d[1]
   59cf0:	bc697b24 	ldr	s4, [x25, x9, lsl #2]
   59cf4:	8b080b28 	add	x8, x25, x8, lsl #2
   59cf8:	9e660349 	fmov	x9, d26
   59cfc:	8b0a0b2a 	add	x10, x25, x10, lsl #2
   59d00:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59d04:	bd400105 	ldr	s5, [x8]
   59d08:	4e183f48 	mov	x8, v26.d[1]
   59d0c:	0d409144 	ld1	{v4.s}[1], [x10]
   59d10:	0d409165 	ld1	{v5.s}[1], [x11]
   59d14:	d360a92a 	ubfx	x10, x9, #32, #11
   59d18:	92402929 	and	x9, x9, #0x7ff
   59d1c:	d360a90b 	ubfx	x11, x8, #32, #11
   59d20:	92402908 	and	x8, x8, #0x7ff
   59d24:	bc697b30 	ldr	s16, [x25, x9, lsl #2]
   59d28:	8b080b28 	add	x8, x25, x8, lsl #2
   59d2c:	8b0a0b2a 	add	x10, x25, x10, lsl #2
   59d30:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59d34:	9e660369 	fmov	x9, d27
   59d38:	bd400111 	ldr	s17, [x8]
   59d3c:	4e183f68 	mov	x8, v27.d[1]
   59d40:	0d409150 	ld1	{v16.s}[1], [x10]
   59d44:	0d409171 	ld1	{v17.s}[1], [x11]
   59d48:	4ec53884 	zip1	v4.2d, v4.2d, v5.2d
   59d4c:	d360a92a 	ubfx	x10, x9, #32, #11
   59d50:	92402929 	and	x9, x9, #0x7ff
   59d54:	d360a90b 	ubfx	x11, x8, #32, #11
   59d58:	92402908 	and	x8, x8, #0x7ff
   59d5c:	8b080b28 	add	x8, x25, x8, lsl #2
   59d60:	8b0a0b2a 	add	x10, x25, x10, lsl #2
   59d64:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59d68:	6f380487 	ushr	v7.4s, v4.4s, #8
   59d6c:	6f2d0485 	ushr	v5.4s, v4.4s, #19
   59d70:	bd400112 	ldr	s18, [x8]
   59d74:	4e3d1cf8 	and	v24.16b, v7.16b, v29.16b
   59d78:	4e183f28 	mov	x8, v25.d[1]
   59d7c:	6f350747 	ushr	v7.4s, v26.4s, #11
   59d80:	4ea694b8 	mla	v24.4s, v5.4s, v6.4s
   59d84:	4ed13a05 	zip1	v5.2d, v16.2d, v17.2d
   59d88:	6f3804b0 	ushr	v16.4s, v5.4s, #8
   59d8c:	bc697b31 	ldr	s17, [x25, x9, lsl #2]
   59d90:	0d409172 	ld1	{v18.s}[1], [x11]
   59d94:	9e660329 	fmov	x9, d25
   59d98:	6f2d04a6 	ushr	v6.4s, v5.4s, #19
   59d9c:	d360a90b 	ubfx	x11, x8, #32, #11
   59da0:	92402908 	and	x8, x8, #0x7ff
   59da4:	8b080b28 	add	x8, x25, x8, lsl #2
   59da8:	bd400113 	ldr	s19, [x8]
   59dac:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59db0:	4e183c08 	mov	x8, v0.d[1]
   59db4:	4e451884 	uzp1	v4.8h, v4.8h, v5.8h
   59db8:	4e3d1e1a 	and	v26.16b, v16.16b, v29.16b
   59dbc:	6f350770 	ushr	v16.4s, v27.4s, #11
   59dc0:	4ea794da 	mla	v26.4s, v6.4s, v7.4s
   59dc4:	0d409151 	ld1	{v17.s}[1], [x10]
   59dc8:	d360a92a 	ubfx	x10, x9, #32, #11
   59dcc:	92402929 	and	x9, x9, #0x7ff
   59dd0:	8b0a0b2a 	add	x10, x25, x10, lsl #2
   59dd4:	4ed23a26 	zip1	v6.2d, v17.2d, v18.2d
   59dd8:	bc697b32 	ldr	s18, [x25, x9, lsl #2]
   59ddc:	0d409173 	ld1	{v19.s}[1], [x11]
   59de0:	4e183c4b 	mov	x11, v2.d[1]
   59de4:	4e183c29 	mov	x9, v1.d[1]
   59de8:	6f3804d1 	ushr	v17.4s, v6.4s, #8
   59dec:	6f2d04c7 	ushr	v7.4s, v6.4s, #19
   59df0:	4e3d1e3b 	and	v27.16b, v17.16b, v29.16b
   59df4:	6f350731 	ushr	v17.4s, v25.4s, #11
   59df8:	4eb094fb 	mla	v27.4s, v7.4s, v16.4s
   59dfc:	0d409152 	ld1	{v18.s}[1], [x10]
   59e00:	4ed33a47 	zip1	v7.2d, v18.2d, v19.2d
   59e04:	6f350413 	ushr	v19.4s, v0.4s, #11
   59e08:	6f3804f2 	ushr	v18.4s, v7.4s, #8
   59e0c:	6f2d04f0 	ushr	v16.4s, v7.4s, #19
   59e10:	4e4718c5 	uzp1	v5.8h, v6.8h, v7.8h
   59e14:	4e3d1e59 	and	v25.16b, v18.16b, v29.16b
   59e18:	4eb19619 	mla	v25.4s, v16.4s, v17.4s
   59e1c:	eb0702ff 	cmp	x23, x7
   59e20:	54000068 	b.hi	59e2c <pivco::simd::neon::decode_byte_rans_neon+0x4cc>  // b.pmore
   59e24:	eb1a01ff 	cmp	x15, x26
   59e28:	54ffddc9 	b.ls	599e0 <pivco::simd::neon::decode_byte_rans_neon+0x80>  // b.plast
   59e2c:	9e66006a 	fmov	x10, d3
   59e30:	d360a98e 	ubfx	x14, x12, #32, #11
   59e34:	9240298c 	and	x12, x12, #0x7ff
   59e38:	8b0e0b2e 	add	x14, x25, x14, lsl #2
   59e3c:	d360a94d 	ubfx	x13, x10, #32, #11
   59e40:	9240294a 	and	x10, x10, #0x7ff
   59e44:	bc6a7b23 	ldr	s3, [x25, x10, lsl #2]
   59e48:	8b0c0b2a 	add	x10, x25, x12, lsl #2
   59e4c:	8b0d0b2d 	add	x13, x25, x13, lsl #2
   59e50:	bd400146 	ldr	s6, [x10]
   59e54:	9e66004a 	fmov	x10, d2
   59e58:	d360a94c 	ubfx	x12, x10, #32, #11
   59e5c:	9240294a 	and	x10, x10, #0x7ff
   59e60:	bc6a7b22 	ldr	s2, [x25, x10, lsl #2]
   59e64:	8b0c0b2c 	add	x12, x25, x12, lsl #2
   59e68:	9e66002a 	fmov	x10, d1
   59e6c:	0d4091a3 	ld1	{v3.s}[1], [x13]
   59e70:	d360a96d 	ubfx	x13, x11, #32, #11
   59e74:	0d4091c6 	ld1	{v6.s}[1], [x14]
   59e78:	9240296b 	and	x11, x11, #0x7ff
   59e7c:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59e80:	8b0d0b2d 	add	x13, x25, x13, lsl #2
   59e84:	4ec63866 	zip1	v6.2d, v3.2d, v6.2d
   59e88:	bd400163 	ldr	s3, [x11]
   59e8c:	0d409182 	ld1	{v2.s}[1], [x12]
   59e90:	d360a94b 	ubfx	x11, x10, #32, #11
   59e94:	9240294a 	and	x10, x10, #0x7ff
   59e98:	d360a92c 	ubfx	x12, x9, #32, #11
   59e9c:	92402929 	and	x9, x9, #0x7ff
   59ea0:	8b090b29 	add	x9, x25, x9, lsl #2
   59ea4:	8b0c0b2c 	add	x12, x25, x12, lsl #2
   59ea8:	bc6a7b21 	ldr	s1, [x25, x10, lsl #2]
   59eac:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59eb0:	0d4091a3 	ld1	{v3.s}[1], [x13]
   59eb4:	0d409161 	ld1	{v1.s}[1], [x11]
   59eb8:	d360a90b 	ubfx	x11, x8, #32, #11
   59ebc:	92402908 	and	x8, x8, #0x7ff
   59ec0:	8b080b28 	add	x8, x25, x8, lsl #2
   59ec4:	8b0b0b2b 	add	x11, x25, x11, lsl #2
   59ec8:	4ec33847 	zip1	v7.2d, v2.2d, v3.2d
   59ecc:	bd400122 	ldr	s2, [x9]
   59ed0:	9e660009 	fmov	x9, d0
   59ed4:	d360a92a 	ubfx	x10, x9, #32, #11
   59ed8:	92402929 	and	x9, x9, #0x7ff
   59edc:	bc697b20 	ldr	s0, [x25, x9, lsl #2]
   59ee0:	8b0a0b2a 	add	x10, x25, x10, lsl #2
   59ee4:	0d409182 	ld1	{v2.s}[1], [x12]
   59ee8:	0d409140 	ld1	{v0.s}[1], [x10]
   59eec:	4ec23830 	zip1	v16.2d, v1.2d, v2.2d
   59ef0:	bd400101 	ldr	s1, [x8]
   59ef4:	0d409161 	ld1	{v1.s}[1], [x11]
   59ef8:	4ec13811 	zip1	v17.2d, v0.2d, v1.2d
   59efc:	4e4718c1 	uzp1	v1.8h, v6.8h, v7.8h
   59f00:	4e051880 	uzp1	v0.16b, v4.16b, v5.16b
   59f04:	4e511a02 	uzp1	v2.8h, v16.8h, v17.8h
   59f08:	6e3f1c00 	eor	v0.16b, v0.16b, v31.16b
   59f0c:	4e021821 	uzp1	v1.16b, v1.16b, v2.16b
   59f10:	6e3f1c21 	eor	v1.16b, v1.16b, v31.16b
   59f14:	eb0702ff 	cmp	x23, x7
   59f18:	54000449 	b.ls	59fa0 <pivco::simd::neon::decode_byte_rans_neon+0x640>  // b.plast
   59f1c:	d100c3a1 	sub	x1, x29, #0x30
   59f20:	ad3cebbb 	stp	q27, q26, [x29, #-112]
   59f24:	aa1803e0 	mov	x0, x24
   59f28:	aa1303e2 	mov	x2, x19
   59f2c:	ad3de3b9 	stp	q25, q24, [x29, #-80]
   59f30:	f81883b3 	stur	x19, [x29, #-120]
   59f34:	aa0703f3 	mov	x19, x7
   59f38:	ad3e87a0 	stp	q0, q1, [x29, #-48]
   59f3c:	3c9703b3 	stur	q19, [x29, #-144]
   59f40:	ad021ff0 	stp	q16, q7, [sp, #64]
   59f44:	3d800ff1 	str	q17, [sp, #48]
   59f48:	ad035be6 	stp	q6, q22, [sp, #96]
   59f4c:	ad0453f5 	stp	q21, q20, [sp, #128]
   59f50:	97fed87c 	bl	10140 <memcpy@plt>
   59f54:	ad41c3f1 	ldp	q17, q16, [sp, #48]
   59f58:	ad429be7 	ldp	q7, q6, [sp, #80]
   59f5c:	ad43d7f6 	ldp	q22, q21, [sp, #112]
   59f60:	aa1303e7 	mov	x7, x19
   59f64:	9100836f 	add	x15, x27, #0x20
   59f68:	4f00061e 	movi	v30.4s, #0x10
   59f6c:	3dc027f4 	ldr	q20, [sp, #144]
   59f70:	3cd703b3 	ldur	q19, [x29, #-144]
   59f74:	ad40f3ff 	ldp	q31, q28, [sp, #16]
   59f78:	b200c3f2 	mov	x18, #0x101010101010101     	// #72340172838076673
   59f7c:	ad7cebbb 	ldp	q27, q26, [x29, #-112]
   59f80:	4f00c4fd 	movi	v29.4s, #0x7, msl #8
   59f84:	f85883b3 	ldur	x19, [x29, #-120]
   59f88:	ad7de3b9 	ldp	q25, q24, [x29, #-80]
   59f8c:	14000006 	b	59fa4 <pivco::simd::neon::decode_byte_rans_neon+0x644>
   59f90:	d503201f 	nop
   59f94:	d503201f 	nop
   59f98:	d503201f 	nop
   59f9c:	d503201f 	nop
   59fa0:	ad000700 	stp	q0, q1, [x24]
   59fa4:	6f3804c1 	ushr	v1.4s, v6.4s, #8
   59fa8:	6f2d04c0 	ushr	v0.4s, v6.4s, #19
   59fac:	4e3d1c23 	and	v3.16b, v1.16b, v29.16b
   59fb0:	6f3804e1 	ushr	v1.4s, v7.4s, #8
   59fb4:	6f2d0624 	ushr	v4.4s, v17.4s, #19
   59fb8:	4eb69403 	mla	v3.4s, v0.4s, v22.4s
   59fbc:	6f2d04e0 	ushr	v0.4s, v7.4s, #19
   59fc0:	4e3d1c22 	and	v2.16b, v1.16b, v29.16b
   59fc4:	6f380601 	ushr	v1.4s, v16.4s, #8
   59fc8:	4eb59402 	mla	v2.4s, v0.4s, v21.4s
   59fcc:	6f2d0600 	ushr	v0.4s, v16.4s, #19
   59fd0:	4e3d1c21 	and	v1.16b, v1.16b, v29.16b
   59fd4:	4eb49401 	mla	v1.4s, v0.4s, v20.4s
   59fd8:	6f380620 	ushr	v0.4s, v17.4s, #8
   59fdc:	4e3d1c00 	and	v0.16b, v0.16b, v29.16b
   59fe0:	4eb39480 	mla	v0.4s, v4.4s, v19.4s
   59fe4:	eb1a01ff 	cmp	x15, x26
   59fe8:	540024c9 	b.ls	5a480 <pivco::simd::neon::decode_byte_rans_neon+0xb20>  // b.plast
   59fec:	1e260308 	fmov	w8, s24
   59ff0:	6b15011f 	cmp	w8, w21
   59ff4:	540000e2 	b.cs	5a010 <pivco::simd::neon::decode_byte_rans_neon+0x6b0>  // b.hs, b.nlast
   59ff8:	eb1a037f 	cmp	x27, x26
   59ffc:	540030e2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a000:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a004:	9100077b 	add	x27, x27, #0x1
   5a008:	2a084128 	orr	w8, w9, w8, lsl #16
   5a00c:	4e041d18 	mov	v24.s[0], w8
   5a010:	0e0c3f08 	mov	w8, v24.s[1]
   5a014:	6b15011f 	cmp	w8, w21
   5a018:	540000e2 	b.cs	5a034 <pivco::simd::neon::decode_byte_rans_neon+0x6d4>  // b.hs, b.nlast
   5a01c:	eb1a037f 	cmp	x27, x26
   5a020:	54002fc2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a024:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a028:	9100077b 	add	x27, x27, #0x1
   5a02c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a030:	4e0c1d18 	mov	v24.s[1], w8
   5a034:	0e143f08 	mov	w8, v24.s[2]
   5a038:	6b15011f 	cmp	w8, w21
   5a03c:	540000e2 	b.cs	5a058 <pivco::simd::neon::decode_byte_rans_neon+0x6f8>  // b.hs, b.nlast
   5a040:	eb1a037f 	cmp	x27, x26
   5a044:	54002ea2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a048:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a04c:	9100077b 	add	x27, x27, #0x1
   5a050:	2a084128 	orr	w8, w9, w8, lsl #16
   5a054:	4e141d18 	mov	v24.s[2], w8
   5a058:	0e1c3f08 	mov	w8, v24.s[3]
   5a05c:	6b15011f 	cmp	w8, w21
   5a060:	540000e2 	b.cs	5a07c <pivco::simd::neon::decode_byte_rans_neon+0x71c>  // b.hs, b.nlast
   5a064:	eb1a037f 	cmp	x27, x26
   5a068:	54002d82 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a06c:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a070:	9100077b 	add	x27, x27, #0x1
   5a074:	2a084128 	orr	w8, w9, w8, lsl #16
   5a078:	4e1c1d18 	mov	v24.s[3], w8
   5a07c:	1e260348 	fmov	w8, s26
   5a080:	6b15011f 	cmp	w8, w21
   5a084:	540000e2 	b.cs	5a0a0 <pivco::simd::neon::decode_byte_rans_neon+0x740>  // b.hs, b.nlast
   5a088:	eb1a037f 	cmp	x27, x26
   5a08c:	54002c62 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a090:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a094:	9100077b 	add	x27, x27, #0x1
   5a098:	2a084128 	orr	w8, w9, w8, lsl #16
   5a09c:	4e041d1a 	mov	v26.s[0], w8
   5a0a0:	0e0c3f48 	mov	w8, v26.s[1]
   5a0a4:	6b15011f 	cmp	w8, w21
   5a0a8:	540000e2 	b.cs	5a0c4 <pivco::simd::neon::decode_byte_rans_neon+0x764>  // b.hs, b.nlast
   5a0ac:	eb1a037f 	cmp	x27, x26
   5a0b0:	54002b42 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a0b4:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a0b8:	9100077b 	add	x27, x27, #0x1
   5a0bc:	2a084128 	orr	w8, w9, w8, lsl #16
   5a0c0:	4e0c1d1a 	mov	v26.s[1], w8
   5a0c4:	0e143f48 	mov	w8, v26.s[2]
   5a0c8:	6b15011f 	cmp	w8, w21
   5a0cc:	540000e2 	b.cs	5a0e8 <pivco::simd::neon::decode_byte_rans_neon+0x788>  // b.hs, b.nlast
   5a0d0:	eb1a037f 	cmp	x27, x26
   5a0d4:	54002a22 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a0d8:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a0dc:	9100077b 	add	x27, x27, #0x1
   5a0e0:	2a084128 	orr	w8, w9, w8, lsl #16
   5a0e4:	4e141d1a 	mov	v26.s[2], w8
   5a0e8:	0e1c3f48 	mov	w8, v26.s[3]
   5a0ec:	6b15011f 	cmp	w8, w21
   5a0f0:	540000e2 	b.cs	5a10c <pivco::simd::neon::decode_byte_rans_neon+0x7ac>  // b.hs, b.nlast
   5a0f4:	eb1a037f 	cmp	x27, x26
   5a0f8:	54002902 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a0fc:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a100:	9100077b 	add	x27, x27, #0x1
   5a104:	2a084128 	orr	w8, w9, w8, lsl #16
   5a108:	4e1c1d1a 	mov	v26.s[3], w8
   5a10c:	1e260368 	fmov	w8, s27
   5a110:	6b15011f 	cmp	w8, w21
   5a114:	540000e2 	b.cs	5a130 <pivco::simd::neon::decode_byte_rans_neon+0x7d0>  // b.hs, b.nlast
   5a118:	eb1a037f 	cmp	x27, x26
   5a11c:	540027e2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a120:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a124:	9100077b 	add	x27, x27, #0x1
   5a128:	2a084128 	orr	w8, w9, w8, lsl #16
   5a12c:	4e041d1b 	mov	v27.s[0], w8
   5a130:	0e0c3f68 	mov	w8, v27.s[1]
   5a134:	6b15011f 	cmp	w8, w21
   5a138:	540000e2 	b.cs	5a154 <pivco::simd::neon::decode_byte_rans_neon+0x7f4>  // b.hs, b.nlast
   5a13c:	eb1a037f 	cmp	x27, x26
   5a140:	540026c2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a144:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a148:	9100077b 	add	x27, x27, #0x1
   5a14c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a150:	4e0c1d1b 	mov	v27.s[1], w8
   5a154:	0e143f68 	mov	w8, v27.s[2]
   5a158:	6b15011f 	cmp	w8, w21
   5a15c:	540000e2 	b.cs	5a178 <pivco::simd::neon::decode_byte_rans_neon+0x818>  // b.hs, b.nlast
   5a160:	eb1a037f 	cmp	x27, x26
   5a164:	540025a2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a168:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a16c:	9100077b 	add	x27, x27, #0x1
   5a170:	2a084128 	orr	w8, w9, w8, lsl #16
   5a174:	4e141d1b 	mov	v27.s[2], w8
   5a178:	0e1c3f68 	mov	w8, v27.s[3]
   5a17c:	6b15011f 	cmp	w8, w21
   5a180:	540000e2 	b.cs	5a19c <pivco::simd::neon::decode_byte_rans_neon+0x83c>  // b.hs, b.nlast
   5a184:	eb1a037f 	cmp	x27, x26
   5a188:	54002482 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a18c:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a190:	9100077b 	add	x27, x27, #0x1
   5a194:	2a084128 	orr	w8, w9, w8, lsl #16
   5a198:	4e1c1d1b 	mov	v27.s[3], w8
   5a19c:	1e260328 	fmov	w8, s25
   5a1a0:	6b15011f 	cmp	w8, w21
   5a1a4:	540000e2 	b.cs	5a1c0 <pivco::simd::neon::decode_byte_rans_neon+0x860>  // b.hs, b.nlast
   5a1a8:	eb1a037f 	cmp	x27, x26
   5a1ac:	54002362 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a1b0:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a1b4:	9100077b 	add	x27, x27, #0x1
   5a1b8:	2a084128 	orr	w8, w9, w8, lsl #16
   5a1bc:	4e041d19 	mov	v25.s[0], w8
   5a1c0:	0e0c3f28 	mov	w8, v25.s[1]
   5a1c4:	6b15011f 	cmp	w8, w21
   5a1c8:	540000e2 	b.cs	5a1e4 <pivco::simd::neon::decode_byte_rans_neon+0x884>  // b.hs, b.nlast
   5a1cc:	eb1a037f 	cmp	x27, x26
   5a1d0:	54002242 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a1d4:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a1d8:	9100077b 	add	x27, x27, #0x1
   5a1dc:	2a084128 	orr	w8, w9, w8, lsl #16
   5a1e0:	4e0c1d19 	mov	v25.s[1], w8
   5a1e4:	0e143f28 	mov	w8, v25.s[2]
   5a1e8:	6b15011f 	cmp	w8, w21
   5a1ec:	540000e2 	b.cs	5a208 <pivco::simd::neon::decode_byte_rans_neon+0x8a8>  // b.hs, b.nlast
   5a1f0:	eb1a037f 	cmp	x27, x26
   5a1f4:	54002122 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a1f8:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a1fc:	9100077b 	add	x27, x27, #0x1
   5a200:	2a084128 	orr	w8, w9, w8, lsl #16
   5a204:	4e141d19 	mov	v25.s[2], w8
   5a208:	0e1c3f28 	mov	w8, v25.s[3]
   5a20c:	6b15011f 	cmp	w8, w21
   5a210:	540000e2 	b.cs	5a22c <pivco::simd::neon::decode_byte_rans_neon+0x8cc>  // b.hs, b.nlast
   5a214:	eb1a037f 	cmp	x27, x26
   5a218:	54002002 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a21c:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a220:	9100077b 	add	x27, x27, #0x1
   5a224:	2a084128 	orr	w8, w9, w8, lsl #16
   5a228:	4e1c1d19 	mov	v25.s[3], w8
   5a22c:	1e260068 	fmov	w8, s3
   5a230:	6b15011f 	cmp	w8, w21
   5a234:	540000e2 	b.cs	5a250 <pivco::simd::neon::decode_byte_rans_neon+0x8f0>  // b.hs, b.nlast
   5a238:	eb1a037f 	cmp	x27, x26
   5a23c:	54001ee2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a240:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a244:	9100077b 	add	x27, x27, #0x1
   5a248:	2a084128 	orr	w8, w9, w8, lsl #16
   5a24c:	4e041d03 	mov	v3.s[0], w8
   5a250:	0e0c3c68 	mov	w8, v3.s[1]
   5a254:	6b15011f 	cmp	w8, w21
   5a258:	540000e2 	b.cs	5a274 <pivco::simd::neon::decode_byte_rans_neon+0x914>  // b.hs, b.nlast
   5a25c:	eb1a037f 	cmp	x27, x26
   5a260:	54001dc2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a264:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a268:	9100077b 	add	x27, x27, #0x1
   5a26c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a270:	4e0c1d03 	mov	v3.s[1], w8
   5a274:	0e143c68 	mov	w8, v3.s[2]
   5a278:	6b15011f 	cmp	w8, w21
   5a27c:	540000e2 	b.cs	5a298 <pivco::simd::neon::decode_byte_rans_neon+0x938>  // b.hs, b.nlast
   5a280:	eb1a037f 	cmp	x27, x26
   5a284:	54001ca2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a288:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a28c:	9100077b 	add	x27, x27, #0x1
   5a290:	2a084128 	orr	w8, w9, w8, lsl #16
   5a294:	4e141d03 	mov	v3.s[2], w8
   5a298:	0e1c3c68 	mov	w8, v3.s[3]
   5a29c:	6b15011f 	cmp	w8, w21
   5a2a0:	540000e2 	b.cs	5a2bc <pivco::simd::neon::decode_byte_rans_neon+0x95c>  // b.hs, b.nlast
   5a2a4:	eb1a037f 	cmp	x27, x26
   5a2a8:	54001b82 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a2ac:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a2b0:	9100077b 	add	x27, x27, #0x1
   5a2b4:	2a084128 	orr	w8, w9, w8, lsl #16
   5a2b8:	4e1c1d03 	mov	v3.s[3], w8
   5a2bc:	1e260048 	fmov	w8, s2
   5a2c0:	6b15011f 	cmp	w8, w21
   5a2c4:	540000e2 	b.cs	5a2e0 <pivco::simd::neon::decode_byte_rans_neon+0x980>  // b.hs, b.nlast
   5a2c8:	eb1a037f 	cmp	x27, x26
   5a2cc:	54001a62 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a2d0:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a2d4:	9100077b 	add	x27, x27, #0x1
   5a2d8:	2a084128 	orr	w8, w9, w8, lsl #16
   5a2dc:	4e041d02 	mov	v2.s[0], w8
   5a2e0:	0e0c3c48 	mov	w8, v2.s[1]
   5a2e4:	6b15011f 	cmp	w8, w21
   5a2e8:	540000e2 	b.cs	5a304 <pivco::simd::neon::decode_byte_rans_neon+0x9a4>  // b.hs, b.nlast
   5a2ec:	eb1a037f 	cmp	x27, x26
   5a2f0:	54001942 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a2f4:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a2f8:	9100077b 	add	x27, x27, #0x1
   5a2fc:	2a084128 	orr	w8, w9, w8, lsl #16
   5a300:	4e0c1d02 	mov	v2.s[1], w8
   5a304:	0e143c48 	mov	w8, v2.s[2]
   5a308:	6b15011f 	cmp	w8, w21
   5a30c:	540000e2 	b.cs	5a328 <pivco::simd::neon::decode_byte_rans_neon+0x9c8>  // b.hs, b.nlast
   5a310:	eb1a037f 	cmp	x27, x26
   5a314:	54001822 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a318:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a31c:	9100077b 	add	x27, x27, #0x1
   5a320:	2a084128 	orr	w8, w9, w8, lsl #16
   5a324:	4e141d02 	mov	v2.s[2], w8
   5a328:	0e1c3c48 	mov	w8, v2.s[3]
   5a32c:	6b15011f 	cmp	w8, w21
   5a330:	540000e2 	b.cs	5a34c <pivco::simd::neon::decode_byte_rans_neon+0x9ec>  // b.hs, b.nlast
   5a334:	eb1a037f 	cmp	x27, x26
   5a338:	54001702 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a33c:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a340:	9100077b 	add	x27, x27, #0x1
   5a344:	2a084128 	orr	w8, w9, w8, lsl #16
   5a348:	4e1c1d02 	mov	v2.s[3], w8
   5a34c:	1e260028 	fmov	w8, s1
   5a350:	6b15011f 	cmp	w8, w21
   5a354:	540000e2 	b.cs	5a370 <pivco::simd::neon::decode_byte_rans_neon+0xa10>  // b.hs, b.nlast
   5a358:	eb1a037f 	cmp	x27, x26
   5a35c:	540015e2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a360:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a364:	9100077b 	add	x27, x27, #0x1
   5a368:	2a084128 	orr	w8, w9, w8, lsl #16
   5a36c:	4e041d01 	mov	v1.s[0], w8
   5a370:	0e0c3c28 	mov	w8, v1.s[1]
   5a374:	6b15011f 	cmp	w8, w21
   5a378:	540000e2 	b.cs	5a394 <pivco::simd::neon::decode_byte_rans_neon+0xa34>  // b.hs, b.nlast
   5a37c:	eb1a037f 	cmp	x27, x26
   5a380:	540014c2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a384:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a388:	9100077b 	add	x27, x27, #0x1
   5a38c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a390:	4e0c1d01 	mov	v1.s[1], w8
   5a394:	0e143c28 	mov	w8, v1.s[2]
   5a398:	6b15011f 	cmp	w8, w21
   5a39c:	540000e2 	b.cs	5a3b8 <pivco::simd::neon::decode_byte_rans_neon+0xa58>  // b.hs, b.nlast
   5a3a0:	eb1a037f 	cmp	x27, x26
   5a3a4:	540013a2 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a3a8:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a3ac:	9100077b 	add	x27, x27, #0x1
   5a3b0:	2a084128 	orr	w8, w9, w8, lsl #16
   5a3b4:	4e141d01 	mov	v1.s[2], w8
   5a3b8:	0e1c3c28 	mov	w8, v1.s[3]
   5a3bc:	6b15011f 	cmp	w8, w21
   5a3c0:	540000e2 	b.cs	5a3dc <pivco::simd::neon::decode_byte_rans_neon+0xa7c>  // b.hs, b.nlast
   5a3c4:	eb1a037f 	cmp	x27, x26
   5a3c8:	54001282 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a3cc:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a3d0:	9100077b 	add	x27, x27, #0x1
   5a3d4:	2a084128 	orr	w8, w9, w8, lsl #16
   5a3d8:	4e1c1d01 	mov	v1.s[3], w8
   5a3dc:	1e260008 	fmov	w8, s0
   5a3e0:	6b15011f 	cmp	w8, w21
   5a3e4:	540000e2 	b.cs	5a400 <pivco::simd::neon::decode_byte_rans_neon+0xaa0>  // b.hs, b.nlast
   5a3e8:	eb1a037f 	cmp	x27, x26
   5a3ec:	54001162 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a3f0:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a3f4:	9100077b 	add	x27, x27, #0x1
   5a3f8:	2a084128 	orr	w8, w9, w8, lsl #16
   5a3fc:	4e041d00 	mov	v0.s[0], w8
   5a400:	0e0c3c08 	mov	w8, v0.s[1]
   5a404:	6b15011f 	cmp	w8, w21
   5a408:	540000e2 	b.cs	5a424 <pivco::simd::neon::decode_byte_rans_neon+0xac4>  // b.hs, b.nlast
   5a40c:	eb1a037f 	cmp	x27, x26
   5a410:	54001042 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a414:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a418:	9100077b 	add	x27, x27, #0x1
   5a41c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a420:	4e0c1d00 	mov	v0.s[1], w8
   5a424:	0e143c08 	mov	w8, v0.s[2]
   5a428:	6b15011f 	cmp	w8, w21
   5a42c:	540000e2 	b.cs	5a448 <pivco::simd::neon::decode_byte_rans_neon+0xae8>  // b.hs, b.nlast
   5a430:	eb1a037f 	cmp	x27, x26
   5a434:	54000f22 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a438:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a43c:	9100077b 	add	x27, x27, #0x1
   5a440:	2a084128 	orr	w8, w9, w8, lsl #16
   5a444:	4e141d00 	mov	v0.s[2], w8
   5a448:	0e1c3c08 	mov	w8, v0.s[3]
   5a44c:	6b15011f 	cmp	w8, w21
   5a450:	54ffc2e2 	b.cs	59cac <pivco::simd::neon::decode_byte_rans_neon+0x34c>  // b.hs, b.nlast
   5a454:	eb1a037f 	cmp	x27, x26
   5a458:	54000e02 	b.cs	5a618 <pivco::simd::neon::decode_byte_rans_neon+0xcb8>  // b.hs, b.nlast
   5a45c:	787b7a89 	ldrh	w9, [x20, x27, lsl #1]
   5a460:	9100077b 	add	x27, x27, #0x1
   5a464:	2a084128 	orr	w8, w9, w8, lsl #16
   5a468:	4e1c1d00 	mov	v0.s[3], w8
   5a46c:	17fffe10 	b	59cac <pivco::simd::neon::decode_byte_rans_neon+0x34c>
   5a470:	d503201f 	nop
   5a474:	d503201f 	nop
   5a478:	d503201f 	nop
   5a47c:	d503201f 	nop
   5a480:	6eb83791 	cmhi	v17.4s, v28.4s, v24.4s
   5a484:	6eba3792 	cmhi	v18.4s, v28.4s, v26.4s
   5a488:	6ebb3793 	cmhi	v19.4s, v28.4s, v27.4s
   5a48c:	6eb93790 	cmhi	v16.4s, v28.4s, v25.4s
   5a490:	d37ffb6b 	lsl	x11, x27, #1
   5a494:	6ea33787 	cmhi	v7.4s, v28.4s, v3.4s
   5a498:	6ea23786 	cmhi	v6.4s, v28.4s, v2.4s
   5a49c:	6ea13785 	cmhi	v5.4s, v28.4s, v1.4s
   5a4a0:	6ea03784 	cmhi	v4.4s, v28.4s, v0.4s
   5a4a4:	4e521a34 	uzp1	v20.8h, v17.8h, v18.8h
   5a4a8:	4e501a75 	uzp1	v21.8h, v19.8h, v16.8h
   5a4ac:	4e4618f6 	uzp1	v22.8h, v7.8h, v6.8h
   5a4b0:	4e4418b7 	uzp1	v23.8h, v5.8h, v4.8h
   5a4b4:	4e3e1e31 	and	v17.16b, v17.16b, v30.16b
   5a4b8:	4e3e1e52 	and	v18.16b, v18.16b, v30.16b
   5a4bc:	4e3e1e10 	and	v16.16b, v16.16b, v30.16b
   5a4c0:	4e3e1ce7 	and	v7.16b, v7.16b, v30.16b
   5a4c4:	4e3e1cc6 	and	v6.16b, v6.16b, v30.16b
   5a4c8:	4e3e1ca5 	and	v5.16b, v5.16b, v30.16b
   5a4cc:	4e3e1c84 	and	v4.16b, v4.16b, v30.16b
   5a4d0:	4e151a94 	uzp1	v20.16b, v20.16b, v21.16b
   5a4d4:	4e171ad5 	uzp1	v21.16b, v22.16b, v23.16b
   5a4d8:	3dc09796 	ldr	q22, [x28, #592]
   5a4dc:	6eb14711 	ushl	v17.4s, v24.4s, v17.4s
   5a4e0:	6eb24752 	ushl	v18.4s, v26.4s, v18.4s
   5a4e4:	6eb04730 	ushl	v16.4s, v25.4s, v16.4s
   5a4e8:	6ea74463 	ushl	v3.4s, v3.4s, v7.4s
   5a4ec:	6ea64442 	ushl	v2.4s, v2.4s, v6.4s
   5a4f0:	6ea54421 	ushl	v1.4s, v1.4s, v5.4s
   5a4f4:	6ea44400 	ushl	v0.4s, v0.4s, v4.4s
   5a4f8:	4e361e94 	and	v20.16b, v20.16b, v22.16b
   5a4fc:	4e361eb5 	and	v21.16b, v21.16b, v22.16b
   5a500:	4e35be94 	addp	v20.16b, v20.16b, v21.16b
   5a504:	4e34be94 	addp	v20.16b, v20.16b, v20.16b
   5a508:	9e660289 	fmov	x9, d20
   5a50c:	0e205a95 	cnt	v21.8b, v20.8b
   5a510:	fc6b6a94 	ldr	d20, [x20, x11]
   5a514:	92400d2a 	and	x10, x9, #0xf
   5a518:	9e6602a8 	fmov	x8, d21
   5a51c:	9b127d08 	mul	x8, x8, x18
   5a520:	3cea7ad5 	ldr	q21, [x22, x10, lsl #4]
   5a524:	d3482d2a 	ubfx	x10, x9, #8, #4
   5a528:	8b28036b 	add	x11, x27, w8, uxtb
   5a52c:	d37ff96b 	lsl	x11, x11, #1
   5a530:	4e150294 	tbl	v20.16b, {v20.16b}, v21.16b
   5a534:	4eb41e38 	orr	v24.16b, v17.16b, v20.16b
   5a538:	3cea7ad1 	ldr	q17, [x22, x10, lsl #4]
   5a53c:	fc6b6a94 	ldr	d20, [x20, x11]
   5a540:	d348fd0b 	lsr	x11, x8, #8
   5a544:	d3504d2a 	ubfx	x10, x9, #16, #4
   5a548:	8b2b036b 	add	x11, x27, w11, uxtb
   5a54c:	d37ff96b 	lsl	x11, x11, #1
   5a550:	4e110291 	tbl	v17.16b, {v20.16b}, v17.16b
   5a554:	4eb11e5a 	orr	v26.16b, v18.16b, v17.16b
   5a558:	3cea7ad2 	ldr	q18, [x22, x10, lsl #4]
   5a55c:	fc6b6a91 	ldr	d17, [x20, x11]
   5a560:	d350fd0b 	lsr	x11, x8, #16
   5a564:	d3586d2a 	ubfx	x10, x9, #24, #4
   5a568:	8b2b036b 	add	x11, x27, w11, uxtb
   5a56c:	d37ff96b 	lsl	x11, x11, #1
   5a570:	4e120231 	tbl	v17.16b, {v17.16b}, v18.16b
   5a574:	4e3e1e72 	and	v18.16b, v19.16b, v30.16b
   5a578:	6eb24772 	ushl	v18.4s, v27.4s, v18.4s
   5a57c:	4eb11e5b 	orr	v27.16b, v18.16b, v17.16b
   5a580:	3cea7ad2 	ldr	q18, [x22, x10, lsl #4]
   5a584:	fc6b6a91 	ldr	d17, [x20, x11]
   5a588:	d358fd0b 	lsr	x11, x8, #24
   5a58c:	d3608d2a 	ubfx	x10, x9, #32, #4
   5a590:	8b2b036b 	add	x11, x27, w11, uxtb
   5a594:	d37ff96b 	lsl	x11, x11, #1
   5a598:	4e120231 	tbl	v17.16b, {v17.16b}, v18.16b
   5a59c:	4eb11e19 	orr	v25.16b, v16.16b, v17.16b
   5a5a0:	3cea7ad1 	ldr	q17, [x22, x10, lsl #4]
   5a5a4:	fc6b6a90 	ldr	d16, [x20, x11]
   5a5a8:	d360fd0b 	lsr	x11, x8, #32
   5a5ac:	d368ad2a 	ubfx	x10, x9, #40, #4
   5a5b0:	8b2b036b 	add	x11, x27, w11, uxtb
   5a5b4:	d37ff96b 	lsl	x11, x11, #1
   5a5b8:	fc6b6a87 	ldr	d7, [x20, x11]
   5a5bc:	d368fd0b 	lsr	x11, x8, #40
   5a5c0:	8b2b036b 	add	x11, x27, w11, uxtb
   5a5c4:	4e110210 	tbl	v16.16b, {v16.16b}, v17.16b
   5a5c8:	d37ff96b 	lsl	x11, x11, #1
   5a5cc:	fc6b6a86 	ldr	d6, [x20, x11]
   5a5d0:	4eb01c63 	orr	v3.16b, v3.16b, v16.16b
   5a5d4:	3cea7ad0 	ldr	q16, [x22, x10, lsl #4]
   5a5d8:	d370cd2a 	ubfx	x10, x9, #48, #4
   5a5dc:	d378ed29 	ubfx	x9, x9, #56, #4
   5a5e0:	3ce97ac5 	ldr	q5, [x22, x9, lsl #4]
   5a5e4:	4e1000e7 	tbl	v7.16b, {v7.16b}, v16.16b
   5a5e8:	4ea71c42 	orr	v2.16b, v2.16b, v7.16b
   5a5ec:	3cea7ac7 	ldr	q7, [x22, x10, lsl #4]
   5a5f0:	d370fd0a 	lsr	x10, x8, #48
   5a5f4:	8b2a036a 	add	x10, x27, w10, uxtb
   5a5f8:	8b48e37b 	add	x27, x27, x8, lsr #56
   5a5fc:	d37ff94a 	lsl	x10, x10, #1
   5a600:	4e0700c6 	tbl	v6.16b, {v6.16b}, v7.16b
   5a604:	4ea61c21 	orr	v1.16b, v1.16b, v6.16b
   5a608:	fc6a6a86 	ldr	d6, [x20, x10]
   5a60c:	4e0500c5 	tbl	v5.16b, {v6.16b}, v5.16b
   5a610:	4ea51c00 	orr	v0.16b, v0.16b, v5.16b
   5a614:	17fffda6 	b	59cac <pivco::simd::neon::decode_byte_rans_neon+0x34c>
   5a618:	aa1f03e0 	mov	x0, xzr
   5a61c:	14000008 	b	5a63c <pivco::simd::neon::decode_byte_rans_neon+0xcdc>
   5a620:	aa1f03fb 	mov	x27, xzr
   5a624:	f94007e8 	ldr	x8, [sp, #8]
   5a628:	52800020 	mov	w0, #0x1                   	// #1
   5a62c:	ad006918 	stp	q24, q26, [x8]
   5a630:	ad01651b 	stp	q27, q25, [x8, #32]
   5a634:	ad020903 	stp	q3, q2, [x8, #64]
   5a638:	ad030101 	stp	q1, q0, [x8, #96]
   5a63c:	aa1b03e1 	mov	x1, x27
   5a640:	a9584ff4 	ldp	x20, x19, [sp, #384]
   5a644:	a95757f6 	ldp	x22, x21, [sp, #368]
   5a648:	a9565ff8 	ldp	x24, x23, [sp, #352]
   5a64c:	a95567fa 	ldp	x26, x25, [sp, #336]
   5a650:	a9546ffc 	ldp	x28, x27, [sp, #320]
   5a654:	a9537bfd 	ldp	x29, x30, [sp, #304]
   5a658:	910643ff 	add	sp, sp, #0x190
   5a65c:	d65f03c0 	ret
