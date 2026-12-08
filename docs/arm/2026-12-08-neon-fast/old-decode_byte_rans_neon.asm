
/dev/shm/pivco-neon-target/bin/major12-norans-neon:     file format elf64-littleaarch64


Disassembly of section .text:

0000000000059960 <pivco::simd::neon::decode_byte_rans_neon>:
   59960:	d106c3ff 	sub	sp, sp, #0x1b0
   59964:	a9157bfd 	stp	x29, x30, [sp, #336]
   59968:	a9166ffc 	stp	x28, x27, [sp, #352]
   5996c:	a91767fa 	stp	x26, x25, [sp, #368]
   59970:	a9185ff8 	stp	x24, x23, [sp, #384]
   59974:	a91957f6 	stp	x22, x21, [sp, #400]
   59978:	a91a4ff4 	stp	x20, x19, [sp, #416]
   5997c:	910543fd 	add	x29, sp, #0x150
   59980:	ad406819 	ldp	q25, q26, [x0]
   59984:	ad41581b 	ldp	q27, q22, [x0, #32]
   59988:	ad426017 	ldp	q23, q24, [x0, #64]
   5998c:	aa0003f4 	mov	x20, x0
   59990:	ad435414 	ldp	q20, q21, [x0, #96]
   59994:	b4004da7 	cbz	x7, 5a348 <pivco::simd::neon::decode_byte_rans_neon+0x9e8>
   59998:	4e040ca0 	dup	v0.4s, w5
   5999c:	4f00c4fc 	movi	v28.4s, #0x7, msl #8
   599a0:	aa0703f5 	mov	x21, x7
   599a4:	aa0603f6 	mov	x22, x6
   599a8:	2a0503f7 	mov	w23, w5
   599ac:	aa0303f8 	mov	x24, x3
   599b0:	4e010c9d 	dup	v29.16b, w4
   599b4:	aa0203f9 	mov	x25, x2
   599b8:	aa0103fa 	mov	x26, x1
   599bc:	aa1f03fc 	mov	x28, xzr
   599c0:	aa1f03f3 	mov	x19, xzr
   599c4:	aa0703fb 	mov	x27, x7
   599c8:	ad0003fd 	stp	q29, q0, [sp]
   599cc:	14000073 	b	59b98 <pivco::simd::neon::decode_byte_rans_neon+0x238>
   599d0:	d503201f 	nop
   599d4:	d503201f 	nop
   599d8:	d503201f 	nop
   599dc:	d503201f 	nop
   599e0:	3dc007e0 	ldr	q0, [sp, #16]
   599e4:	90000368 	adrp	x8, c5000 <anon.68842c175bc7246099816a08eb61dadb.82.llvm.5581262627741990651+0x3bf3>
   599e8:	b200c3ea 	mov	x10, #0x101010101010101     	// #72340172838076673
   599ec:	f00003ac 	adrp	x12, d0000 <algoTime+0x410>
   599f0:	9106418c 	add	x12, x12, #0x190
   599f4:	d37ffa6b 	lsl	x11, x19, #1
   599f8:	6eb93405 	cmhi	v5.4s, v0.4s, v25.4s
   599fc:	6eba3406 	cmhi	v6.4s, v0.4s, v26.4s
   59a00:	6ebb3407 	cmhi	v7.4s, v0.4s, v27.4s
   59a04:	6eb63404 	cmhi	v4.4s, v0.4s, v22.4s
   59a08:	6eb73403 	cmhi	v3.4s, v0.4s, v23.4s
   59a0c:	6eb83402 	cmhi	v2.4s, v0.4s, v24.4s
   59a10:	6eb43401 	cmhi	v1.4s, v0.4s, v20.4s
   59a14:	6eb53400 	cmhi	v0.4s, v0.4s, v21.4s
   59a18:	4e4618b0 	uzp1	v16.8h, v5.8h, v6.8h
   59a1c:	4e4418f1 	uzp1	v17.8h, v7.8h, v4.8h
   59a20:	4e421872 	uzp1	v18.8h, v3.8h, v2.8h
   59a24:	4e401833 	uzp1	v19.8h, v1.8h, v0.8h
   59a28:	4e111a10 	uzp1	v16.16b, v16.16b, v17.16b
   59a2c:	4e131a51 	uzp1	v17.16b, v18.16b, v19.16b
   59a30:	3dc0b112 	ldr	q18, [x8, #704]
   59a34:	4e321e10 	and	v16.16b, v16.16b, v18.16b
   59a38:	4e321e31 	and	v17.16b, v17.16b, v18.16b
   59a3c:	4e31be10 	addp	v16.16b, v16.16b, v17.16b
   59a40:	4e30be10 	addp	v16.16b, v16.16b, v16.16b
   59a44:	0e205a11 	cnt	v17.8b, v16.8b
   59a48:	9e660209 	fmov	x9, d16
   59a4c:	fc6b6b30 	ldr	d16, [x25, x11]
   59a50:	9e660228 	fmov	x8, d17
   59a54:	9b0a7d08 	mul	x8, x8, x10
   59a58:	92400d2a 	and	x10, x9, #0xf
   59a5c:	3cea7991 	ldr	q17, [x12, x10, lsl #4]
   59a60:	d3482d2a 	ubfx	x10, x9, #8, #4
   59a64:	8b28026b 	add	x11, x19, w8, uxtb
   59a68:	d37ff96b 	lsl	x11, x11, #1
   59a6c:	4e110210 	tbl	v16.16b, {v16.16b}, v17.16b
   59a70:	4f305731 	shl	v17.4s, v25.4s, #16
   59a74:	4eb01e30 	orr	v16.16b, v17.16b, v16.16b
   59a78:	6ea51e19 	bit	v25.16b, v16.16b, v5.16b
   59a7c:	3cea7985 	ldr	q5, [x12, x10, lsl #4]
   59a80:	fc6b6b30 	ldr	d16, [x25, x11]
   59a84:	d348fd0b 	lsr	x11, x8, #8
   59a88:	d3504d2a 	ubfx	x10, x9, #16, #4
   59a8c:	8b2b026b 	add	x11, x19, w11, uxtb
   59a90:	d37ff96b 	lsl	x11, x11, #1
   59a94:	4e050205 	tbl	v5.16b, {v16.16b}, v5.16b
   59a98:	4f305750 	shl	v16.4s, v26.4s, #16
   59a9c:	4ea51e05 	orr	v5.16b, v16.16b, v5.16b
   59aa0:	6ea61cba 	bit	v26.16b, v5.16b, v6.16b
   59aa4:	3cea7986 	ldr	q6, [x12, x10, lsl #4]
   59aa8:	fc6b6b25 	ldr	d5, [x25, x11]
   59aac:	d350fd0b 	lsr	x11, x8, #16
   59ab0:	d3586d2a 	ubfx	x10, x9, #24, #4
   59ab4:	8b2b026b 	add	x11, x19, w11, uxtb
   59ab8:	d37ff96b 	lsl	x11, x11, #1
   59abc:	4e0600a5 	tbl	v5.16b, {v5.16b}, v6.16b
   59ac0:	4f305766 	shl	v6.4s, v27.4s, #16
   59ac4:	4ea51cc5 	orr	v5.16b, v6.16b, v5.16b
   59ac8:	3cea7986 	ldr	q6, [x12, x10, lsl #4]
   59acc:	d3608d2a 	ubfx	x10, x9, #32, #4
   59ad0:	6ea71cbb 	bit	v27.16b, v5.16b, v7.16b
   59ad4:	fc6b6b25 	ldr	d5, [x25, x11]
   59ad8:	d358fd0b 	lsr	x11, x8, #24
   59adc:	8b2b026b 	add	x11, x19, w11, uxtb
   59ae0:	d37ff96b 	lsl	x11, x11, #1
   59ae4:	4e0600a5 	tbl	v5.16b, {v5.16b}, v6.16b
   59ae8:	4f3056c6 	shl	v6.4s, v22.4s, #16
   59aec:	4ea51cc5 	orr	v5.16b, v6.16b, v5.16b
   59af0:	6ea41cb6 	bit	v22.16b, v5.16b, v4.16b
   59af4:	3cea7985 	ldr	q5, [x12, x10, lsl #4]
   59af8:	fc6b6b24 	ldr	d4, [x25, x11]
   59afc:	d360fd0b 	lsr	x11, x8, #32
   59b00:	d368ad2a 	ubfx	x10, x9, #40, #4
   59b04:	8b2b026b 	add	x11, x19, w11, uxtb
   59b08:	d37ff96b 	lsl	x11, x11, #1
   59b0c:	4e050084 	tbl	v4.16b, {v4.16b}, v5.16b
   59b10:	4f3056e5 	shl	v5.4s, v23.4s, #16
   59b14:	4ea41ca4 	orr	v4.16b, v5.16b, v4.16b
   59b18:	6ea31c97 	bit	v23.16b, v4.16b, v3.16b
   59b1c:	3cea7984 	ldr	q4, [x12, x10, lsl #4]
   59b20:	fc6b6b23 	ldr	d3, [x25, x11]
   59b24:	d368fd0b 	lsr	x11, x8, #40
   59b28:	d370cd2a 	ubfx	x10, x9, #48, #4
   59b2c:	d378ed29 	ubfx	x9, x9, #56, #4
   59b30:	8b2b026b 	add	x11, x19, w11, uxtb
   59b34:	d37ff96b 	lsl	x11, x11, #1
   59b38:	4e040063 	tbl	v3.16b, {v3.16b}, v4.16b
   59b3c:	4f305704 	shl	v4.4s, v24.4s, #16
   59b40:	4ea31c83 	orr	v3.16b, v4.16b, v3.16b
   59b44:	6ea21c78 	bit	v24.16b, v3.16b, v2.16b
   59b48:	3cea7983 	ldr	q3, [x12, x10, lsl #4]
   59b4c:	fc6b6b22 	ldr	d2, [x25, x11]
   59b50:	d370fd0a 	lsr	x10, x8, #48
   59b54:	8b2a026a 	add	x10, x19, w10, uxtb
   59b58:	8b48e273 	add	x19, x19, x8, lsr #56
   59b5c:	d37ff94a 	lsl	x10, x10, #1
   59b60:	4e030042 	tbl	v2.16b, {v2.16b}, v3.16b
   59b64:	4f305683 	shl	v3.4s, v20.4s, #16
   59b68:	4ea21c62 	orr	v2.16b, v3.16b, v2.16b
   59b6c:	6ea11c54 	bit	v20.16b, v2.16b, v1.16b
   59b70:	3ce97981 	ldr	q1, [x12, x9, lsl #4]
   59b74:	fc6a6b22 	ldr	d2, [x25, x10]
   59b78:	4e010041 	tbl	v1.16b, {v2.16b}, v1.16b
   59b7c:	4f3056a2 	shl	v2.4s, v21.4s, #16
   59b80:	4ea11c41 	orr	v1.16b, v2.16b, v1.16b
   59b84:	6ea01c35 	bit	v21.16b, v1.16b, v0.16b
   59b88:	910082d6 	add	x22, x22, #0x20
   59b8c:	d100837b 	sub	x27, x27, #0x20
   59b90:	eb15039f 	cmp	x28, x21
   59b94:	54003dc2 	b.cs	5a34c <pivco::simd::neon::decode_byte_rans_neon+0x9ec>  // b.hs, b.nlast
   59b98:	4e3c1f20 	and	v0.16b, v25.16b, v28.16b
   59b9c:	4e3c1f42 	and	v2.16b, v26.16b, v28.16b
   59ba0:	9100839c 	add	x28, x28, #0x20
   59ba4:	4e183c08 	mov	x8, v0.d[1]
   59ba8:	d360fd0b 	lsr	x11, x8, #32
   59bac:	9e660009 	fmov	x9, d0
   59bb0:	d360fd2a 	lsr	x10, x9, #32
   59bb4:	92402929 	and	x9, x9, #0x7ff
   59bb8:	92402908 	and	x8, x8, #0x7ff
   59bbc:	8b080b48 	add	x8, x26, x8, lsl #2
   59bc0:	bc697b40 	ldr	s0, [x26, x9, lsl #2]
   59bc4:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59bc8:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59bcc:	9e660049 	fmov	x9, d2
   59bd0:	bd400101 	ldr	s1, [x8]
   59bd4:	4e183c48 	mov	x8, v2.d[1]
   59bd8:	0d409140 	ld1	{v0.s}[1], [x10]
   59bdc:	d360fd2a 	lsr	x10, x9, #32
   59be0:	0d409161 	ld1	{v1.s}[1], [x11]
   59be4:	92402929 	and	x9, x9, #0x7ff
   59be8:	d360fd0b 	lsr	x11, x8, #32
   59bec:	92402908 	and	x8, x8, #0x7ff
   59bf0:	8b080b48 	add	x8, x26, x8, lsl #2
   59bf4:	bc697b42 	ldr	s2, [x26, x9, lsl #2]
   59bf8:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59bfc:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59c00:	bd400103 	ldr	s3, [x8]
   59c04:	4ec13805 	zip1	v5.2d, v0.2d, v1.2d
   59c08:	4e3c1f60 	and	v0.16b, v27.16b, v28.16b
   59c0c:	0d409142 	ld1	{v2.s}[1], [x10]
   59c10:	0d409163 	ld1	{v3.s}[1], [x11]
   59c14:	4ec33844 	zip1	v4.2d, v2.2d, v3.2d
   59c18:	4e183c08 	mov	x8, v0.d[1]
   59c1c:	9e660009 	fmov	x9, d0
   59c20:	d360fd2a 	lsr	x10, x9, #32
   59c24:	92402929 	and	x9, x9, #0x7ff
   59c28:	d360fd0b 	lsr	x11, x8, #32
   59c2c:	92402908 	and	x8, x8, #0x7ff
   59c30:	8b080b48 	add	x8, x26, x8, lsl #2
   59c34:	bc697b40 	ldr	s0, [x26, x9, lsl #2]
   59c38:	bd400101 	ldr	s1, [x8]
   59c3c:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59c40:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59c44:	4e3c1ee2 	and	v2.16b, v23.16b, v28.16b
   59c48:	0d409140 	ld1	{v0.s}[1], [x10]
   59c4c:	0d409161 	ld1	{v1.s}[1], [x11]
   59c50:	4ec13806 	zip1	v6.2d, v0.2d, v1.2d
   59c54:	4e3c1ec0 	and	v0.16b, v22.16b, v28.16b
   59c58:	4e183c08 	mov	x8, v0.d[1]
   59c5c:	9e660009 	fmov	x9, d0
   59c60:	d360fd2a 	lsr	x10, x9, #32
   59c64:	92402929 	and	x9, x9, #0x7ff
   59c68:	d360fd0b 	lsr	x11, x8, #32
   59c6c:	92402908 	and	x8, x8, #0x7ff
   59c70:	8b080b48 	add	x8, x26, x8, lsl #2
   59c74:	bc697b40 	ldr	s0, [x26, x9, lsl #2]
   59c78:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59c7c:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59c80:	bd400101 	ldr	s1, [x8]
   59c84:	4e183c48 	mov	x8, v2.d[1]
   59c88:	9e660049 	fmov	x9, d2
   59c8c:	4e3c1ea2 	and	v2.16b, v21.16b, v28.16b
   59c90:	0d409140 	ld1	{v0.s}[1], [x10]
   59c94:	0d409161 	ld1	{v1.s}[1], [x11]
   59c98:	d360fd2a 	lsr	x10, x9, #32
   59c9c:	92402929 	and	x9, x9, #0x7ff
   59ca0:	d360fd0b 	lsr	x11, x8, #32
   59ca4:	92402908 	and	x8, x8, #0x7ff
   59ca8:	8b080b48 	add	x8, x26, x8, lsl #2
   59cac:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59cb0:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59cb4:	4ec13807 	zip1	v7.2d, v0.2d, v1.2d
   59cb8:	bc697b40 	ldr	s0, [x26, x9, lsl #2]
   59cbc:	bd400101 	ldr	s1, [x8]
   59cc0:	0d409161 	ld1	{v1.s}[1], [x11]
   59cc4:	0d409140 	ld1	{v0.s}[1], [x10]
   59cc8:	4ec13810 	zip1	v16.2d, v0.2d, v1.2d
   59ccc:	4e3c1f00 	and	v0.16b, v24.16b, v28.16b
   59cd0:	4e183c08 	mov	x8, v0.d[1]
   59cd4:	9e660009 	fmov	x9, d0
   59cd8:	d360fd2a 	lsr	x10, x9, #32
   59cdc:	92402929 	and	x9, x9, #0x7ff
   59ce0:	d360fd0b 	lsr	x11, x8, #32
   59ce4:	92402908 	and	x8, x8, #0x7ff
   59ce8:	8b080b48 	add	x8, x26, x8, lsl #2
   59cec:	bc697b40 	ldr	s0, [x26, x9, lsl #2]
   59cf0:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59cf4:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59cf8:	bd400101 	ldr	s1, [x8]
   59cfc:	0d409140 	ld1	{v0.s}[1], [x10]
   59d00:	0d409161 	ld1	{v1.s}[1], [x11]
   59d04:	4ec13811 	zip1	v17.2d, v0.2d, v1.2d
   59d08:	4e3c1e80 	and	v0.16b, v20.16b, v28.16b
   59d0c:	4e183c08 	mov	x8, v0.d[1]
   59d10:	9e660009 	fmov	x9, d0
   59d14:	d360fd2a 	lsr	x10, x9, #32
   59d18:	92402929 	and	x9, x9, #0x7ff
   59d1c:	d360fd0b 	lsr	x11, x8, #32
   59d20:	92402908 	and	x8, x8, #0x7ff
   59d24:	bc697b40 	ldr	s0, [x26, x9, lsl #2]
   59d28:	8b080b48 	add	x8, x26, x8, lsl #2
   59d2c:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59d30:	9e660049 	fmov	x9, d2
   59d34:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59d38:	bd400101 	ldr	s1, [x8]
   59d3c:	4e183c48 	mov	x8, v2.d[1]
   59d40:	0d409140 	ld1	{v0.s}[1], [x10]
   59d44:	0d409161 	ld1	{v1.s}[1], [x11]
   59d48:	d360fd2a 	lsr	x10, x9, #32
   59d4c:	92402929 	and	x9, x9, #0x7ff
   59d50:	d360fd0b 	lsr	x11, x8, #32
   59d54:	92402908 	and	x8, x8, #0x7ff
   59d58:	bc697b42 	ldr	s2, [x26, x9, lsl #2]
   59d5c:	8b080b48 	add	x8, x26, x8, lsl #2
   59d60:	8b0a0b4a 	add	x10, x26, x10, lsl #2
   59d64:	8b0b0b4b 	add	x11, x26, x11, lsl #2
   59d68:	bd400103 	ldr	s3, [x8]
   59d6c:	0d409142 	ld1	{v2.s}[1], [x10]
   59d70:	0d409163 	ld1	{v3.s}[1], [x11]
   59d74:	4ec13812 	zip1	v18.2d, v0.2d, v1.2d
   59d78:	4e4418a0 	uzp1	v0.8h, v5.8h, v4.8h
   59d7c:	4e4718c1 	uzp1	v1.8h, v6.8h, v7.8h
   59d80:	4e011800 	uzp1	v0.16b, v0.16b, v1.16b
   59d84:	4e511a01 	uzp1	v1.8h, v16.8h, v17.8h
   59d88:	6e3d1c00 	eor	v0.16b, v0.16b, v29.16b
   59d8c:	4ec33843 	zip1	v3.2d, v2.2d, v3.2d
   59d90:	4e431a42 	uzp1	v2.8h, v18.8h, v3.8h
   59d94:	4e021821 	uzp1	v1.16b, v1.16b, v2.16b
   59d98:	6e3d1c21 	eor	v1.16b, v1.16b, v29.16b
   59d9c:	eb15039f 	cmp	x28, x21
   59da0:	54000369 	b.ls	59e0c <pivco::simd::neon::decode_byte_rans_neon+0x4ac>  // b.plast
   59da4:	d100c3a1 	sub	x1, x29, #0x30
   59da8:	ad3be3b9 	stp	q25, q24, [x29, #-144]
   59dac:	aa1603e0 	mov	x0, x22
   59db0:	aa1b03e2 	mov	x2, x27
   59db4:	ad3cdbb7 	stp	q23, q22, [x29, #-112]
   59db8:	3c9603ba 	stur	q26, [x29, #-160]
   59dbc:	ad3dd3b5 	stp	q21, q20, [x29, #-80]
   59dc0:	3d800bf2 	str	q18, [sp, #32]
   59dc4:	ad3e87a0 	stp	q0, q1, [x29, #-48]
   59dc8:	ad01c7e3 	stp	q3, q17, [sp, #48]
   59dcc:	ad029ff0 	stp	q16, q7, [sp, #80]
   59dd0:	ad0397e6 	stp	q6, q5, [sp, #112]
   59dd4:	ad04efe4 	stp	q4, q27, [sp, #144]
   59dd8:	97fed8da 	bl	10140 <memcpy@plt>
   59ddc:	ad410ff2 	ldp	q18, q3, [sp, #32]
   59de0:	ad4243f1 	ldp	q17, q16, [sp, #64]
   59de4:	ad431be7 	ldp	q7, q6, [sp, #96]
   59de8:	4f00c4fc 	movi	v28.4s, #0x7, msl #8
   59dec:	3dc003fd 	ldr	q29, [sp]
   59df0:	3dc02bfb 	ldr	q27, [sp, #160]
   59df4:	ad4413e5 	ldp	q5, q4, [sp, #128]
   59df8:	3cdc03b4 	ldur	q20, [x29, #-64]
   59dfc:	ad7b67ba 	ldp	q26, q25, [x29, #-160]
   59e00:	ad7c5fb8 	ldp	q24, q23, [x29, #-128]
   59e04:	ad7d57b6 	ldp	q22, q21, [x29, #-96]
   59e08:	14000002 	b	59e10 <pivco::simd::neon::decode_byte_rans_neon+0x4b0>
   59e0c:	ad0006c0 	stp	q0, q1, [x22]
   59e10:	6f3804a1 	ushr	v1.4s, v5.4s, #8
   59e14:	6f2d04a0 	ushr	v0.4s, v5.4s, #19
   59e18:	91008268 	add	x8, x19, #0x20
   59e1c:	6f350722 	ushr	v2.4s, v25.4s, #11
   59e20:	4e3c1c39 	and	v25.16b, v1.16b, v28.16b
   59e24:	6f380481 	ushr	v1.4s, v4.4s, #8
   59e28:	4ea29419 	mla	v25.4s, v0.4s, v2.4s
   59e2c:	6f2d0480 	ushr	v0.4s, v4.4s, #19
   59e30:	6f350742 	ushr	v2.4s, v26.4s, #11
   59e34:	4e3c1c3a 	and	v26.16b, v1.16b, v28.16b
   59e38:	6f3804c1 	ushr	v1.4s, v6.4s, #8
   59e3c:	4ea2941a 	mla	v26.4s, v0.4s, v2.4s
   59e40:	6f2d04c0 	ushr	v0.4s, v6.4s, #19
   59e44:	6f350762 	ushr	v2.4s, v27.4s, #11
   59e48:	4e3c1c3b 	and	v27.16b, v1.16b, v28.16b
   59e4c:	6f3804e1 	ushr	v1.4s, v7.4s, #8
   59e50:	4ea2941b 	mla	v27.4s, v0.4s, v2.4s
   59e54:	6f2d04e0 	ushr	v0.4s, v7.4s, #19
   59e58:	6f3506c2 	ushr	v2.4s, v22.4s, #11
   59e5c:	4e3c1c36 	and	v22.16b, v1.16b, v28.16b
   59e60:	6f380601 	ushr	v1.4s, v16.4s, #8
   59e64:	4ea29416 	mla	v22.4s, v0.4s, v2.4s
   59e68:	6f2d0600 	ushr	v0.4s, v16.4s, #19
   59e6c:	6f3506e2 	ushr	v2.4s, v23.4s, #11
   59e70:	4e3c1c37 	and	v23.16b, v1.16b, v28.16b
   59e74:	6f380621 	ushr	v1.4s, v17.4s, #8
   59e78:	4ea29417 	mla	v23.4s, v0.4s, v2.4s
   59e7c:	6f2d0620 	ushr	v0.4s, v17.4s, #19
   59e80:	6f350702 	ushr	v2.4s, v24.4s, #11
   59e84:	4e3c1c38 	and	v24.16b, v1.16b, v28.16b
   59e88:	6f380641 	ushr	v1.4s, v18.4s, #8
   59e8c:	4ea29418 	mla	v24.4s, v0.4s, v2.4s
   59e90:	6f2d0640 	ushr	v0.4s, v18.4s, #19
   59e94:	6f350682 	ushr	v2.4s, v20.4s, #11
   59e98:	4e3c1c34 	and	v20.16b, v1.16b, v28.16b
   59e9c:	6f3506a1 	ushr	v1.4s, v21.4s, #11
   59ea0:	4ea29414 	mla	v20.4s, v0.4s, v2.4s
   59ea4:	6f380460 	ushr	v0.4s, v3.4s, #8
   59ea8:	4e3c1c15 	and	v21.16b, v0.16b, v28.16b
   59eac:	6f2d0460 	ushr	v0.4s, v3.4s, #19
   59eb0:	4ea19415 	mla	v21.4s, v0.4s, v1.4s
   59eb4:	eb18011f 	cmp	x8, x24
   59eb8:	54ffd949 	b.ls	599e0 <pivco::simd::neon::decode_byte_rans_neon+0x80>  // b.plast
   59ebc:	1e260328 	fmov	w8, s25
   59ec0:	6b17011f 	cmp	w8, w23
   59ec4:	540000e2 	b.cs	59ee0 <pivco::simd::neon::decode_byte_rans_neon+0x580>  // b.hs, b.nlast
   59ec8:	eb18027f 	cmp	x19, x24
   59ecc:	540023a2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59ed0:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59ed4:	91000673 	add	x19, x19, #0x1
   59ed8:	2a084128 	orr	w8, w9, w8, lsl #16
   59edc:	4e041d19 	mov	v25.s[0], w8
   59ee0:	0e0c3f28 	mov	w8, v25.s[1]
   59ee4:	6b17011f 	cmp	w8, w23
   59ee8:	540000e2 	b.cs	59f04 <pivco::simd::neon::decode_byte_rans_neon+0x5a4>  // b.hs, b.nlast
   59eec:	eb18027f 	cmp	x19, x24
   59ef0:	54002282 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59ef4:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59ef8:	91000673 	add	x19, x19, #0x1
   59efc:	2a084128 	orr	w8, w9, w8, lsl #16
   59f00:	4e0c1d19 	mov	v25.s[1], w8
   59f04:	0e143f28 	mov	w8, v25.s[2]
   59f08:	6b17011f 	cmp	w8, w23
   59f0c:	540000e2 	b.cs	59f28 <pivco::simd::neon::decode_byte_rans_neon+0x5c8>  // b.hs, b.nlast
   59f10:	eb18027f 	cmp	x19, x24
   59f14:	54002162 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59f18:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59f1c:	91000673 	add	x19, x19, #0x1
   59f20:	2a084128 	orr	w8, w9, w8, lsl #16
   59f24:	4e141d19 	mov	v25.s[2], w8
   59f28:	0e1c3f28 	mov	w8, v25.s[3]
   59f2c:	6b17011f 	cmp	w8, w23
   59f30:	540000e2 	b.cs	59f4c <pivco::simd::neon::decode_byte_rans_neon+0x5ec>  // b.hs, b.nlast
   59f34:	eb18027f 	cmp	x19, x24
   59f38:	54002042 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59f3c:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59f40:	91000673 	add	x19, x19, #0x1
   59f44:	2a084128 	orr	w8, w9, w8, lsl #16
   59f48:	4e1c1d19 	mov	v25.s[3], w8
   59f4c:	1e260348 	fmov	w8, s26
   59f50:	6b17011f 	cmp	w8, w23
   59f54:	540000e2 	b.cs	59f70 <pivco::simd::neon::decode_byte_rans_neon+0x610>  // b.hs, b.nlast
   59f58:	eb18027f 	cmp	x19, x24
   59f5c:	54001f22 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59f60:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59f64:	91000673 	add	x19, x19, #0x1
   59f68:	2a084128 	orr	w8, w9, w8, lsl #16
   59f6c:	4e041d1a 	mov	v26.s[0], w8
   59f70:	0e0c3f48 	mov	w8, v26.s[1]
   59f74:	6b17011f 	cmp	w8, w23
   59f78:	540000e2 	b.cs	59f94 <pivco::simd::neon::decode_byte_rans_neon+0x634>  // b.hs, b.nlast
   59f7c:	eb18027f 	cmp	x19, x24
   59f80:	54001e02 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59f84:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59f88:	91000673 	add	x19, x19, #0x1
   59f8c:	2a084128 	orr	w8, w9, w8, lsl #16
   59f90:	4e0c1d1a 	mov	v26.s[1], w8
   59f94:	0e143f48 	mov	w8, v26.s[2]
   59f98:	6b17011f 	cmp	w8, w23
   59f9c:	540000e2 	b.cs	59fb8 <pivco::simd::neon::decode_byte_rans_neon+0x658>  // b.hs, b.nlast
   59fa0:	eb18027f 	cmp	x19, x24
   59fa4:	54001ce2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59fa8:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59fac:	91000673 	add	x19, x19, #0x1
   59fb0:	2a084128 	orr	w8, w9, w8, lsl #16
   59fb4:	4e141d1a 	mov	v26.s[2], w8
   59fb8:	0e1c3f48 	mov	w8, v26.s[3]
   59fbc:	6b17011f 	cmp	w8, w23
   59fc0:	540000e2 	b.cs	59fdc <pivco::simd::neon::decode_byte_rans_neon+0x67c>  // b.hs, b.nlast
   59fc4:	eb18027f 	cmp	x19, x24
   59fc8:	54001bc2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59fcc:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59fd0:	91000673 	add	x19, x19, #0x1
   59fd4:	2a084128 	orr	w8, w9, w8, lsl #16
   59fd8:	4e1c1d1a 	mov	v26.s[3], w8
   59fdc:	1e260368 	fmov	w8, s27
   59fe0:	6b17011f 	cmp	w8, w23
   59fe4:	540000e2 	b.cs	5a000 <pivco::simd::neon::decode_byte_rans_neon+0x6a0>  // b.hs, b.nlast
   59fe8:	eb18027f 	cmp	x19, x24
   59fec:	54001aa2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   59ff0:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   59ff4:	91000673 	add	x19, x19, #0x1
   59ff8:	2a084128 	orr	w8, w9, w8, lsl #16
   59ffc:	4e041d1b 	mov	v27.s[0], w8
   5a000:	0e0c3f68 	mov	w8, v27.s[1]
   5a004:	6b17011f 	cmp	w8, w23
   5a008:	540000e2 	b.cs	5a024 <pivco::simd::neon::decode_byte_rans_neon+0x6c4>  // b.hs, b.nlast
   5a00c:	eb18027f 	cmp	x19, x24
   5a010:	54001982 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a014:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a018:	91000673 	add	x19, x19, #0x1
   5a01c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a020:	4e0c1d1b 	mov	v27.s[1], w8
   5a024:	0e143f68 	mov	w8, v27.s[2]
   5a028:	6b17011f 	cmp	w8, w23
   5a02c:	540000e2 	b.cs	5a048 <pivco::simd::neon::decode_byte_rans_neon+0x6e8>  // b.hs, b.nlast
   5a030:	eb18027f 	cmp	x19, x24
   5a034:	54001862 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a038:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a03c:	91000673 	add	x19, x19, #0x1
   5a040:	2a084128 	orr	w8, w9, w8, lsl #16
   5a044:	4e141d1b 	mov	v27.s[2], w8
   5a048:	0e1c3f68 	mov	w8, v27.s[3]
   5a04c:	6b17011f 	cmp	w8, w23
   5a050:	540000e2 	b.cs	5a06c <pivco::simd::neon::decode_byte_rans_neon+0x70c>  // b.hs, b.nlast
   5a054:	eb18027f 	cmp	x19, x24
   5a058:	54001742 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a05c:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a060:	91000673 	add	x19, x19, #0x1
   5a064:	2a084128 	orr	w8, w9, w8, lsl #16
   5a068:	4e1c1d1b 	mov	v27.s[3], w8
   5a06c:	1e2602c8 	fmov	w8, s22
   5a070:	6b17011f 	cmp	w8, w23
   5a074:	540000e2 	b.cs	5a090 <pivco::simd::neon::decode_byte_rans_neon+0x730>  // b.hs, b.nlast
   5a078:	eb18027f 	cmp	x19, x24
   5a07c:	54001622 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a080:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a084:	91000673 	add	x19, x19, #0x1
   5a088:	2a084128 	orr	w8, w9, w8, lsl #16
   5a08c:	4e041d16 	mov	v22.s[0], w8
   5a090:	0e0c3ec8 	mov	w8, v22.s[1]
   5a094:	6b17011f 	cmp	w8, w23
   5a098:	540000e2 	b.cs	5a0b4 <pivco::simd::neon::decode_byte_rans_neon+0x754>  // b.hs, b.nlast
   5a09c:	eb18027f 	cmp	x19, x24
   5a0a0:	54001502 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a0a4:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a0a8:	91000673 	add	x19, x19, #0x1
   5a0ac:	2a084128 	orr	w8, w9, w8, lsl #16
   5a0b0:	4e0c1d16 	mov	v22.s[1], w8
   5a0b4:	0e143ec8 	mov	w8, v22.s[2]
   5a0b8:	6b17011f 	cmp	w8, w23
   5a0bc:	540000e2 	b.cs	5a0d8 <pivco::simd::neon::decode_byte_rans_neon+0x778>  // b.hs, b.nlast
   5a0c0:	eb18027f 	cmp	x19, x24
   5a0c4:	540013e2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a0c8:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a0cc:	91000673 	add	x19, x19, #0x1
   5a0d0:	2a084128 	orr	w8, w9, w8, lsl #16
   5a0d4:	4e141d16 	mov	v22.s[2], w8
   5a0d8:	0e1c3ec8 	mov	w8, v22.s[3]
   5a0dc:	6b17011f 	cmp	w8, w23
   5a0e0:	540000e2 	b.cs	5a0fc <pivco::simd::neon::decode_byte_rans_neon+0x79c>  // b.hs, b.nlast
   5a0e4:	eb18027f 	cmp	x19, x24
   5a0e8:	540012c2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a0ec:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a0f0:	91000673 	add	x19, x19, #0x1
   5a0f4:	2a084128 	orr	w8, w9, w8, lsl #16
   5a0f8:	4e1c1d16 	mov	v22.s[3], w8
   5a0fc:	1e2602e8 	fmov	w8, s23
   5a100:	6b17011f 	cmp	w8, w23
   5a104:	540000e2 	b.cs	5a120 <pivco::simd::neon::decode_byte_rans_neon+0x7c0>  // b.hs, b.nlast
   5a108:	eb18027f 	cmp	x19, x24
   5a10c:	540011a2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a110:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a114:	91000673 	add	x19, x19, #0x1
   5a118:	2a084128 	orr	w8, w9, w8, lsl #16
   5a11c:	4e041d17 	mov	v23.s[0], w8
   5a120:	0e0c3ee8 	mov	w8, v23.s[1]
   5a124:	6b17011f 	cmp	w8, w23
   5a128:	540000e2 	b.cs	5a144 <pivco::simd::neon::decode_byte_rans_neon+0x7e4>  // b.hs, b.nlast
   5a12c:	eb18027f 	cmp	x19, x24
   5a130:	54001082 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a134:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a138:	91000673 	add	x19, x19, #0x1
   5a13c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a140:	4e0c1d17 	mov	v23.s[1], w8
   5a144:	0e143ee8 	mov	w8, v23.s[2]
   5a148:	6b17011f 	cmp	w8, w23
   5a14c:	540000e2 	b.cs	5a168 <pivco::simd::neon::decode_byte_rans_neon+0x808>  // b.hs, b.nlast
   5a150:	eb18027f 	cmp	x19, x24
   5a154:	54000f62 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a158:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a15c:	91000673 	add	x19, x19, #0x1
   5a160:	2a084128 	orr	w8, w9, w8, lsl #16
   5a164:	4e141d17 	mov	v23.s[2], w8
   5a168:	0e1c3ee8 	mov	w8, v23.s[3]
   5a16c:	6b17011f 	cmp	w8, w23
   5a170:	540000e2 	b.cs	5a18c <pivco::simd::neon::decode_byte_rans_neon+0x82c>  // b.hs, b.nlast
   5a174:	eb18027f 	cmp	x19, x24
   5a178:	54000e42 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a17c:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a180:	91000673 	add	x19, x19, #0x1
   5a184:	2a084128 	orr	w8, w9, w8, lsl #16
   5a188:	4e1c1d17 	mov	v23.s[3], w8
   5a18c:	1e260308 	fmov	w8, s24
   5a190:	6b17011f 	cmp	w8, w23
   5a194:	540000e2 	b.cs	5a1b0 <pivco::simd::neon::decode_byte_rans_neon+0x850>  // b.hs, b.nlast
   5a198:	eb18027f 	cmp	x19, x24
   5a19c:	54000d22 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a1a0:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a1a4:	91000673 	add	x19, x19, #0x1
   5a1a8:	2a084128 	orr	w8, w9, w8, lsl #16
   5a1ac:	4e041d18 	mov	v24.s[0], w8
   5a1b0:	0e0c3f08 	mov	w8, v24.s[1]
   5a1b4:	6b17011f 	cmp	w8, w23
   5a1b8:	540000e2 	b.cs	5a1d4 <pivco::simd::neon::decode_byte_rans_neon+0x874>  // b.hs, b.nlast
   5a1bc:	eb18027f 	cmp	x19, x24
   5a1c0:	54000c02 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a1c4:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a1c8:	91000673 	add	x19, x19, #0x1
   5a1cc:	2a084128 	orr	w8, w9, w8, lsl #16
   5a1d0:	4e0c1d18 	mov	v24.s[1], w8
   5a1d4:	0e143f08 	mov	w8, v24.s[2]
   5a1d8:	6b17011f 	cmp	w8, w23
   5a1dc:	540000e2 	b.cs	5a1f8 <pivco::simd::neon::decode_byte_rans_neon+0x898>  // b.hs, b.nlast
   5a1e0:	eb18027f 	cmp	x19, x24
   5a1e4:	54000ae2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a1e8:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a1ec:	91000673 	add	x19, x19, #0x1
   5a1f0:	2a084128 	orr	w8, w9, w8, lsl #16
   5a1f4:	4e141d18 	mov	v24.s[2], w8
   5a1f8:	0e1c3f08 	mov	w8, v24.s[3]
   5a1fc:	6b17011f 	cmp	w8, w23
   5a200:	540000e2 	b.cs	5a21c <pivco::simd::neon::decode_byte_rans_neon+0x8bc>  // b.hs, b.nlast
   5a204:	eb18027f 	cmp	x19, x24
   5a208:	540009c2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a20c:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a210:	91000673 	add	x19, x19, #0x1
   5a214:	2a084128 	orr	w8, w9, w8, lsl #16
   5a218:	4e1c1d18 	mov	v24.s[3], w8
   5a21c:	1e260288 	fmov	w8, s20
   5a220:	6b17011f 	cmp	w8, w23
   5a224:	540000e2 	b.cs	5a240 <pivco::simd::neon::decode_byte_rans_neon+0x8e0>  // b.hs, b.nlast
   5a228:	eb18027f 	cmp	x19, x24
   5a22c:	540008a2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a230:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a234:	91000673 	add	x19, x19, #0x1
   5a238:	2a084128 	orr	w8, w9, w8, lsl #16
   5a23c:	4e041d14 	mov	v20.s[0], w8
   5a240:	0e0c3e88 	mov	w8, v20.s[1]
   5a244:	6b17011f 	cmp	w8, w23
   5a248:	540000e2 	b.cs	5a264 <pivco::simd::neon::decode_byte_rans_neon+0x904>  // b.hs, b.nlast
   5a24c:	eb18027f 	cmp	x19, x24
   5a250:	54000782 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a254:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a258:	91000673 	add	x19, x19, #0x1
   5a25c:	2a084128 	orr	w8, w9, w8, lsl #16
   5a260:	4e0c1d14 	mov	v20.s[1], w8
   5a264:	0e143e88 	mov	w8, v20.s[2]
   5a268:	6b17011f 	cmp	w8, w23
   5a26c:	540000e2 	b.cs	5a288 <pivco::simd::neon::decode_byte_rans_neon+0x928>  // b.hs, b.nlast
   5a270:	eb18027f 	cmp	x19, x24
   5a274:	54000662 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a278:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a27c:	91000673 	add	x19, x19, #0x1
   5a280:	2a084128 	orr	w8, w9, w8, lsl #16
   5a284:	4e141d14 	mov	v20.s[2], w8
   5a288:	0e1c3e88 	mov	w8, v20.s[3]
   5a28c:	6b17011f 	cmp	w8, w23
   5a290:	540000e2 	b.cs	5a2ac <pivco::simd::neon::decode_byte_rans_neon+0x94c>  // b.hs, b.nlast
   5a294:	eb18027f 	cmp	x19, x24
   5a298:	54000542 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a29c:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a2a0:	91000673 	add	x19, x19, #0x1
   5a2a4:	2a084128 	orr	w8, w9, w8, lsl #16
   5a2a8:	4e1c1d14 	mov	v20.s[3], w8
   5a2ac:	1e2602a8 	fmov	w8, s21
   5a2b0:	6b17011f 	cmp	w8, w23
   5a2b4:	540000e2 	b.cs	5a2d0 <pivco::simd::neon::decode_byte_rans_neon+0x970>  // b.hs, b.nlast
   5a2b8:	eb18027f 	cmp	x19, x24
   5a2bc:	54000422 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a2c0:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a2c4:	91000673 	add	x19, x19, #0x1
   5a2c8:	2a084128 	orr	w8, w9, w8, lsl #16
   5a2cc:	4e041d15 	mov	v21.s[0], w8
   5a2d0:	0e0c3ea8 	mov	w8, v21.s[1]
   5a2d4:	6b17011f 	cmp	w8, w23
   5a2d8:	540000e2 	b.cs	5a2f4 <pivco::simd::neon::decode_byte_rans_neon+0x994>  // b.hs, b.nlast
   5a2dc:	eb18027f 	cmp	x19, x24
   5a2e0:	54000302 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a2e4:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a2e8:	91000673 	add	x19, x19, #0x1
   5a2ec:	2a084128 	orr	w8, w9, w8, lsl #16
   5a2f0:	4e0c1d15 	mov	v21.s[1], w8
   5a2f4:	0e143ea8 	mov	w8, v21.s[2]
   5a2f8:	6b17011f 	cmp	w8, w23
   5a2fc:	540000e2 	b.cs	5a318 <pivco::simd::neon::decode_byte_rans_neon+0x9b8>  // b.hs, b.nlast
   5a300:	eb18027f 	cmp	x19, x24
   5a304:	540001e2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a308:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a30c:	91000673 	add	x19, x19, #0x1
   5a310:	2a084128 	orr	w8, w9, w8, lsl #16
   5a314:	4e141d15 	mov	v21.s[2], w8
   5a318:	0e1c3ea8 	mov	w8, v21.s[3]
   5a31c:	6b17011f 	cmp	w8, w23
   5a320:	54ffc342 	b.cs	59b88 <pivco::simd::neon::decode_byte_rans_neon+0x228>  // b.hs, b.nlast
   5a324:	eb18027f 	cmp	x19, x24
   5a328:	540000c2 	b.cs	5a340 <pivco::simd::neon::decode_byte_rans_neon+0x9e0>  // b.hs, b.nlast
   5a32c:	78737b29 	ldrh	w9, [x25, x19, lsl #1]
   5a330:	91000673 	add	x19, x19, #0x1
   5a334:	2a084128 	orr	w8, w9, w8, lsl #16
   5a338:	4e1c1d15 	mov	v21.s[3], w8
   5a33c:	17fffe13 	b	59b88 <pivco::simd::neon::decode_byte_rans_neon+0x228>
   5a340:	aa1f03e0 	mov	x0, xzr
   5a344:	14000007 	b	5a360 <pivco::simd::neon::decode_byte_rans_neon+0xa00>
   5a348:	aa1f03f3 	mov	x19, xzr
   5a34c:	52800020 	mov	w0, #0x1                   	// #1
   5a350:	ad006a99 	stp	q25, q26, [x20]
   5a354:	ad015a9b 	stp	q27, q22, [x20, #32]
   5a358:	ad026297 	stp	q23, q24, [x20, #64]
   5a35c:	ad035694 	stp	q20, q21, [x20, #96]
   5a360:	aa1303e1 	mov	x1, x19
   5a364:	a95a4ff4 	ldp	x20, x19, [sp, #416]
   5a368:	a95957f6 	ldp	x22, x21, [sp, #400]
   5a36c:	a9585ff8 	ldp	x24, x23, [sp, #384]
   5a370:	a95767fa 	ldp	x26, x25, [sp, #368]
   5a374:	a9566ffc 	ldp	x28, x27, [sp, #352]
   5a378:	a9557bfd 	ldp	x29, x30, [sp, #336]
   5a37c:	9106c3ff 	add	sp, sp, #0x1b0
   5a380:	d65f03c0 	ret
