<pivco::simd::neon::merge_vec_vec_neon>:
   56f40:	91004048 	add	x8, x2, #0x10
   56f44:	eb08009f 	cmp	x4, x8
   56f48:	fa4820c0 	ccmp	x6, x8, #0x0, cs	// cs = hs, nlast
   56f4c:	54001fa3 	b.cc	57340 <pivco::simd::neon::merge_vec_vec_neon+0x400>  // b.lo, b.ul, b.last
   56f50:	a9bd7bfd 	stp	x29, x30, [sp, #-48]!
   56f54:	a90157f6 	stp	x22, x21, [sp, #16]
   56f58:	a9024ff4 	stp	x20, x19, [sp, #32]
   56f5c:	910003fd 	mov	x29, sp
   56f60:	f100fc5f 	cmp	x2, #0x3f
   56f64:	54000269 	b.ls	56fb0 <pivco::simd::neon::merge_vec_vec_neon+0x70>  // b.plast
   56f68:	f9400011 	ldr	x17, [x0]
   56f6c:	fd400000 	ldr	d0, [x0]
   56f70:	0e205800 	cnt	v0.8b, v0.8b
   56f74:	b200c3e9 	mov	x9, #0x101010101010101     	// #72340172838076673
   56f78:	9e660008 	fmov	x8, d0
   56f7c:	9b097d12 	mul	x18, x8, x9
   56f80:	f101fc5f 	cmp	x2, #0x7f
   56f84:	540000a9 	b.ls	56f98 <pivco::simd::neon::merge_vec_vec_neon+0x58>  // b.plast
   56f88:	8b0200e8 	add	x8, x7, x2
   56f8c:	d102010d 	sub	x13, x8, #0x80
   56f90:	eb0d00ff 	cmp	x7, x13
   56f94:	540001e9 	b.ls	56fd0 <pivco::simd::neon::merge_vec_vec_neon+0x90>  // b.plast
   56f98:	aa1203eb 	mov	x11, x18
   56f9c:	aa1103ec 	mov	x12, x17
   56fa0:	aa0703e8 	mov	x8, x7
   56fa4:	aa0503e9 	mov	x9, x5
   56fa8:	aa0303ea 	mov	x10, x3
   56fac:	1400004e 	b	570e4 <pivco::simd::neon::merge_vec_vec_neon+0x1a4>
   56fb0:	aa1f03e9 	mov	x9, xzr
   56fb4:	aa0703e8 	mov	x8, x7
   56fb8:	aa0503eb 	mov	x11, x5
   56fbc:	aa0303ea 	mov	x10, x3
   56fc0:	9100412c 	add	x12, x9, #0x10
   56fc4:	eb02019f 	cmp	x12, x2
   56fc8:	54000fc9 	b.ls	571c0 <pivco::simd::neon::merge_vec_vec_neon+0x280>  // b.plast
   56fcc:	1400009a 	b	57234 <pivco::simd::neon::merge_vec_vec_neon+0x2f4>
   56fd0:	91002013 	add	x19, x0, #0x8
   56fd4:	b200c3ee 	mov	x14, #0x101010101010101     	// #72340172838076673
   56fd8:	9000040f 	adrp	x15, d6000 <pivco::simd::P16REV_TABB0+0x19c0>
   56fdc:	911901ef 	add	x15, x15, #0x640
   56fe0:	b0000410 	adrp	x16, d7000 <pivco::simd::G_MERGE_SHUF0+0x9c0>
   56fe4:	91190210 	add	x16, x16, #0x640
   56fe8:	aa0303ea 	mov	x10, x3
   56fec:	aa0503e9 	mov	x9, x5
   56ff0:	aa0703e8 	mov	x8, x7
   56ff4:	aa1303e1 	mov	x1, x19
   56ff8:	d503201f 	nop
   56ffc:	d503201f 	nop
   57000:	f840842c 	ldr	x12, [x1], #8
   57004:	fd400260 	ldr	d0, [x19]
   57008:	0e205800 	cnt	v0.8b, v0.8b
   5700c:	92401e35 	and	x21, x17, #0xff
   57010:	d3505e36 	ubfx	x22, x17, #16, #8
   57014:	d3483e53 	ubfx	x19, x18, #8, #8
   57018:	53187e54 	lsr	w20, w18, #24
   5701c:	9e66000b 	fmov	x11, d0
   57020:	3cf579e0 	ldr	q0, [x15, x21, lsl #4]
   57024:	d3483e35 	ubfx	x21, x17, #8, #8
   57028:	3cf57a01 	ldr	q1, [x16, x21, lsl #4]
   5702c:	cb130155 	sub	x21, x10, x19
   57030:	9b0e7d6b 	mul	x11, x11, x14
   57034:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57038:	3dc00121 	ldr	q1, [x9]
   5703c:	3dc00142 	ldr	q2, [x10]
   57040:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57044:	3d800100 	str	q0, [x8]
   57048:	3cf679e0 	ldr	q0, [x15, x22, lsl #4]
   5704c:	53187e36 	lsr	w22, w17, #24
   57050:	3cf67a01 	ldr	q1, [x16, x22, lsl #4]
   57054:	d3609e36 	ubfx	x22, x17, #32, #8
   57058:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   5705c:	3cf36921 	ldr	q1, [x9, x19]
   57060:	3dc006a2 	ldr	q2, [x21, #16]
   57064:	cb140155 	sub	x21, x10, x20
   57068:	d368be53 	ubfx	x19, x18, #40, #8
   5706c:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57070:	3d800500 	str	q0, [x8, #16]
   57074:	3cf679e0 	ldr	q0, [x15, x22, lsl #4]
   57078:	d368be36 	ubfx	x22, x17, #40, #8
   5707c:	3cf67a01 	ldr	q1, [x16, x22, lsl #4]
   57080:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57084:	3cf46921 	ldr	q1, [x9, x20]
   57088:	3dc00aa2 	ldr	q2, [x21, #32]
   5708c:	d370de35 	ubfx	x21, x17, #48, #8
   57090:	d378fe31 	lsr	x17, x17, #56
   57094:	cb130154 	sub	x20, x10, x19
   57098:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   5709c:	3d800900 	str	q0, [x8, #32]
   570a0:	3cf579e0 	ldr	q0, [x15, x21, lsl #4]
   570a4:	3cf17a01 	ldr	q1, [x16, x17, lsl #4]
   570a8:	d378fe51 	lsr	x17, x18, #56
   570ac:	aa0b03f2 	mov	x18, x11
   570b0:	cb11014a 	sub	x10, x10, x17
   570b4:	9101014a 	add	x10, x10, #0x40
   570b8:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   570bc:	3cf36921 	ldr	q1, [x9, x19]
   570c0:	3dc00e82 	ldr	q2, [x20, #48]
   570c4:	8b110129 	add	x9, x9, x17
   570c8:	aa0103f3 	mov	x19, x1
   570cc:	aa0c03f1 	mov	x17, x12
   570d0:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   570d4:	3d800d00 	str	q0, [x8, #48]
   570d8:	91010108 	add	x8, x8, #0x40
   570dc:	eb0d011f 	cmp	x8, x13
   570e0:	54fff909 	b.ls	57000 <pivco::simd::neon::merge_vec_vec_neon+0xc0>  // b.plast
   570e4:	92401d90 	and	x16, x12, #0xff
   570e8:	f00003f1 	adrp	x17, d6000 <pivco::simd::P16REV_TABB0+0x19c0>
   570ec:	91190231 	add	x17, x17, #0x640
   570f0:	d3483d92 	ubfx	x18, x12, #8, #8
   570f4:	53187d81 	lsr	w1, w12, #24
   570f8:	d3483d6d 	ubfx	x13, x11, #8, #8
   570fc:	3cf07a20 	ldr	q0, [x17, x16, lsl #4]
   57100:	90000410 	adrp	x16, d7000 <pivco::simd::G_MERGE_SHUF0+0x9c0>
   57104:	91190210 	add	x16, x16, #0x640
   57108:	53187d6e 	lsr	w14, w11, #24
   5710c:	d368bd6f 	ubfx	x15, x11, #40, #8
   57110:	3cf27a01 	ldr	q1, [x16, x18, lsl #4]
   57114:	d3505d92 	ubfx	x18, x12, #16, #8
   57118:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   5711c:	3dc00121 	ldr	q1, [x9]
   57120:	3dc00142 	ldr	q2, [x10]
   57124:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57128:	3d800100 	str	q0, [x8]
   5712c:	3cf27a20 	ldr	q0, [x17, x18, lsl #4]
   57130:	cb0d0152 	sub	x18, x10, x13
   57134:	3ce17a01 	ldr	q1, [x16, x1, lsl #4]
   57138:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   5713c:	3ced6921 	ldr	q1, [x9, x13]
   57140:	3dc00642 	ldr	q2, [x18, #16]
   57144:	d3609d92 	ubfx	x18, x12, #32, #8
   57148:	cb0e014d 	sub	x13, x10, x14
   5714c:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57150:	3d800500 	str	q0, [x8, #16]
   57154:	3cf27a20 	ldr	q0, [x17, x18, lsl #4]
   57158:	d368bd92 	ubfx	x18, x12, #40, #8
   5715c:	3cf27a01 	ldr	q1, [x16, x18, lsl #4]
   57160:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57164:	3cee6921 	ldr	q1, [x9, x14]
   57168:	3dc009a2 	ldr	q2, [x13, #32]
   5716c:	d370dd8e 	ubfx	x14, x12, #48, #8
   57170:	d378fd8c 	lsr	x12, x12, #56
   57174:	cb0f014d 	sub	x13, x10, x15
   57178:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   5717c:	3d800900 	str	q0, [x8, #32]
   57180:	3cee7a20 	ldr	q0, [x17, x14, lsl #4]
   57184:	3cec7a01 	ldr	q1, [x16, x12, lsl #4]
   57188:	d378fd6c 	lsr	x12, x11, #56
   5718c:	8b0c012b 	add	x11, x9, x12
   57190:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57194:	3cef6921 	ldr	q1, [x9, x15]
   57198:	3dc00da2 	ldr	q2, [x13, #48]
   5719c:	cb0c0149 	sub	x9, x10, x12
   571a0:	9101012a 	add	x10, x9, #0x40
   571a4:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   571a8:	3d800d00 	str	q0, [x8, #48]
   571ac:	91010108 	add	x8, x8, #0x40
   571b0:	cb070109 	sub	x9, x8, x7
   571b4:	9100412c 	add	x12, x9, #0x10
   571b8:	eb02019f 	cmp	x12, x2
   571bc:	540003c8 	b.hi	57234 <pivco::simd::neon::merge_vec_vec_neon+0x2f4>  // b.pmore
   571c0:	f00003ec 	adrp	x12, d6000 <pivco::simd::P16REV_TABB0+0x19c0>
   571c4:	9119018c 	add	x12, x12, #0x640
   571c8:	9000040d 	adrp	x13, d7000 <pivco::simd::G_MERGE_SHUF0+0x9c0>
   571cc:	911901ad 	add	x13, x13, #0x640
   571d0:	d000040e 	adrp	x14, d9000 <pivco::simd::COMPRESS_RIGHT_TAB+0x1c0>
   571d4:	911a0dce 	add	x14, x14, #0x683
   571d8:	d503201f 	nop
   571dc:	d503201f 	nop
   571e0:	d343fd2f 	lsr	x15, x9, #3
   571e4:	786f680f 	ldrh	w15, [x0, x15]
   571e8:	92401df0 	and	x16, x15, #0xff
   571ec:	d348fdef 	lsr	x15, x15, #8
   571f0:	3cf07980 	ldr	q0, [x12, x16, lsl #4]
   571f4:	3cef79a1 	ldr	q1, [x13, x15, lsl #4]
   571f8:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   571fc:	3dc00161 	ldr	q1, [x11]
   57200:	3dc00142 	ldr	q2, [x10]
   57204:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57208:	3c810500 	str	q0, [x8], #16
   5720c:	387069d0 	ldrb	w16, [x14, x16]
   57210:	386f69cf 	ldrb	w15, [x14, x15]
   57214:	8b1001ef 	add	x15, x15, x16
   57218:	cb0f014a 	sub	x10, x10, x15
   5721c:	8b0f016b 	add	x11, x11, x15
   57220:	9100812f 	add	x15, x9, #0x20
   57224:	91004129 	add	x9, x9, #0x10
   57228:	9100414a 	add	x10, x10, #0x10
   5722c:	eb0201ff 	cmp	x15, x2
   57230:	54fffd89 	b.ls	571e0 <pivco::simd::neon::merge_vec_vec_neon+0x2a0>  // b.plast
   57234:	9100212c 	add	x12, x9, #0x8
   57238:	eb02019f 	cmp	x12, x2
   5723c:	54000288 	b.hi	5728c <pivco::simd::neon::merge_vec_vec_neon+0x34c>  // b.pmore
   57240:	d343fd29 	lsr	x9, x9, #3
   57244:	f00003ed 	adrp	x13, d6000 <pivco::simd::P16REV_TABB0+0x19c0>
   57248:	911901ad 	add	x13, x13, #0x640
   5724c:	fd400141 	ldr	d1, [x10]
   57250:	fd400160 	ldr	d0, [x11]
   57254:	38696809 	ldrb	w9, [x0, x9]
   57258:	3ce979a2 	ldr	q2, [x13, x9, lsl #4]
   5725c:	b000036d 	adrp	x13, c4000 <anon.ea72dc7535eb5986de4145d638669204.82.llvm.9047174688098384282+0x2d0b>
   57260:	3dc259a3 	ldr	q3, [x13, #2400]
   57264:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   57268:	4e022000 	tbl	v0.16b, {v0.16b-v1.16b}, v2.16b
   5726c:	fd000100 	str	d0, [x8]
   57270:	d0000408 	adrp	x8, d9000 <pivco::simd::COMPRESS_RIGHT_TAB+0x1c0>
   57274:	911a0d08 	add	x8, x8, #0x683
   57278:	38696908 	ldrb	w8, [x8, x9]
   5727c:	aa0c03e9 	mov	x9, x12
   57280:	8b08016b 	add	x11, x11, x8
   57284:	cb080148 	sub	x8, x10, x8
   57288:	9100210a 	add	x10, x8, #0x8
   5728c:	cb050168 	sub	x8, x11, x5
   57290:	eb02013f 	cmp	x9, x2
   57294:	a9424ff4 	ldp	x20, x19, [sp, #32]
   57298:	a94157f6 	ldp	x22, x21, [sp, #16]
   5729c:	a8c37bfd 	ldp	x29, x30, [sp], #48
   572a0:	540004c2 	b.cs	57338 <pivco::simd::neon::merge_vec_vec_neon+0x3f8>  // b.hs, b.nlast
   572a4:	cb03014a 	sub	x10, x10, x3
   572a8:	14000007 	b	572c4 <pivco::simd::neon::merge_vec_vec_neon+0x384>
   572ac:	386868ab 	ldrb	w11, [x5, x8]
   572b0:	382968eb 	strb	w11, [x7, x9]
   572b4:	91000508 	add	x8, x8, #0x1
   572b8:	91000529 	add	x9, x9, #0x1
   572bc:	eb09005f 	cmp	x2, x9
   572c0:	540003c0 	b.eq	57338 <pivco::simd::neon::merge_vec_vec_neon+0x3f8>  // b.none
   572c4:	d343fd2b 	lsr	x11, x9, #3
   572c8:	1200092c 	and	w12, w9, #0x7
   572cc:	386b680b 	ldrb	w11, [x0, x11]
   572d0:	1acc256b 	lsr	w11, w11, w12
   572d4:	3600016b 	tbz	w11, #0, 57300 <pivco::simd::neon::merge_vec_vec_neon+0x3c0>
   572d8:	eb06011f 	cmp	x8, x6
   572dc:	54fffe83 	b.cc	572ac <pivco::simd::neon::merge_vec_vec_neon+0x36c>  // b.lo, b.ul, b.last
   572e0:	382968ff 	strb	wzr, [x7, x9]
   572e4:	91000508 	add	x8, x8, #0x1
   572e8:	91000529 	add	x9, x9, #0x1
   572ec:	eb09005f 	cmp	x2, x9
   572f0:	54fffea1 	b.ne	572c4 <pivco::simd::neon::merge_vec_vec_neon+0x384>  // b.any
   572f4:	14000011 	b	57338 <pivco::simd::neon::merge_vec_vec_neon+0x3f8>
   572f8:	d503201f 	nop
   572fc:	d503201f 	nop
   57300:	eb04015f 	cmp	x10, x4
   57304:	54000102 	b.cs	57324 <pivco::simd::neon::merge_vec_vec_neon+0x3e4>  // b.hs, b.nlast
   57308:	386a686b 	ldrb	w11, [x3, x10]
   5730c:	9100054a 	add	x10, x10, #0x1
   57310:	382968eb 	strb	w11, [x7, x9]
   57314:	91000529 	add	x9, x9, #0x1
   57318:	eb09005f 	cmp	x2, x9
   5731c:	54fffd41 	b.ne	572c4 <pivco::simd::neon::merge_vec_vec_neon+0x384>  // b.any
   57320:	14000006 	b	57338 <pivco::simd::neon::merge_vec_vec_neon+0x3f8>
   57324:	9100054a 	add	x10, x10, #0x1
   57328:	382968ff 	strb	wzr, [x7, x9]
   5732c:	91000529 	add	x9, x9, #0x1
   57330:	eb09005f 	cmp	x2, x9
   57334:	54fffc81 	b.ne	572c4 <pivco::simd::neon::merge_vec_vec_neon+0x384>  // b.any
   57338:	aa0803e0 	mov	x0, x8
   5733c:	d65f03c0 	ret
   57340:	17fee650 	b	10c80 <pivco::simd::neon::merge_vec_vec_neon_checked>
   57344:	d503201f 	nop
   57348:	d503201f 	nop
   5734c:	d503201f 	nop
   57350:	d503201f 	nop
   57354:	d503201f 	nop
   57358:	d503201f 	nop
   5735c:	d503201f 	nop
