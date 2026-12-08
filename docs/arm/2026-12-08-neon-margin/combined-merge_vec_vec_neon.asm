<pivco::simd::neon::merge_vec_vec_neon>:
   56f40:	91004048 	add	x8, x2, #0x10
   56f44:	eb08009f 	cmp	x4, x8
   56f48:	fa4820c0 	ccmp	x6, x8, #0x0, cs	// cs = hs, nlast
   56f4c:	540052a3 	b.cc	579a0 <pivco::simd::neon::merge_vec_vec_neon+0xa60>  // b.lo, b.ul, b.last
   56f50:	a9bd7bfd 	stp	x29, x30, [sp, #-48]!
   56f54:	a90157f6 	stp	x22, x21, [sp, #16]
   56f58:	a9024ff4 	stp	x20, x19, [sp, #32]
   56f5c:	910003fd 	mov	x29, sp
   56f60:	90000408 	adrp	x8, d6000 <pivco::simd::P16REV_TABB0+0x1940>
   56f64:	911b0108 	add	x8, x8, #0x6c0
   56f68:	b0000409 	adrp	x9, d7000 <pivco::simd::G_MERGE_SHUF0+0x940>
   56f6c:	911b0129 	add	x9, x9, #0x6c0
   56f70:	f103fc5f 	cmp	x2, #0xff
   56f74:	540001a9 	b.ls	56fa8 <pivco::simd::neon::merge_vec_vec_neon+0x68>  // b.plast
   56f78:	3dc00002 	ldr	q2, [x0]
   56f7c:	4e205843 	cnt	v3.16b, v2.16b
   56f80:	9100400a 	add	x10, x0, #0x10
   56f84:	5280200b 	mov	w11, #0x100                 	// #256
   56f88:	3dc00140 	ldr	q0, [x10]
   56f8c:	4e205801 	cnt	v1.16b, v0.16b
   56f90:	f108005f 	cmp	x2, #0x200
   56f94:	540001a2 	b.cs	56fc8 <pivco::simd::neon::merge_vec_vec_neon+0x88>  // b.hs, b.nlast
   56f98:	aa0703ea 	mov	x10, x7
   56f9c:	aa0503ed 	mov	x13, x5
   56fa0:	aa0303ee 	mov	x14, x3
   56fa4:	140000dd 	b	57318 <pivco::simd::neon::merge_vec_vec_neon+0x3d8>
   56fa8:	aa1f03eb 	mov	x11, xzr
   56fac:	aa0703ea 	mov	x10, x7
   56fb0:	aa0503ec 	mov	x12, x5
   56fb4:	aa0303ed 	mov	x13, x3
   56fb8:	9101016e 	add	x14, x11, #0x40
   56fbc:	eb0201df 	cmp	x14, x2
   56fc0:	54003389 	b.ls	57630 <pivco::simd::neon::merge_vec_vec_neon+0x6f0>  // b.plast
   56fc4:	14000219 	b	57828 <pivco::simd::neon::merge_vec_vec_neon+0x8e8>
   56fc8:	b200c3ec 	mov	x12, #0x101010101010101     	// #72340172838076673
   56fcc:	aa0303ee 	mov	x14, x3
   56fd0:	aa0503ed 	mov	x13, x5
   56fd4:	aa0703ea 	mov	x10, x7
   56fd8:	d503201f 	nop
   56fdc:	d503201f 	nop
   56fe0:	8b4b0c12 	add	x18, x0, x11, lsr #3
   56fe4:	4e083c53 	mov	x19, v2.d[0]
   56fe8:	4e083c6f 	mov	x15, v3.d[0]
   56fec:	9b0c7def 	mul	x15, x15, x12
   56ff0:	4e183c51 	mov	x17, v2.d[1]
   56ff4:	4e183c70 	mov	x16, v3.d[1]
   56ff8:	9b0c7e10 	mul	x16, x16, x12
   56ffc:	3dc00242 	ldr	q2, [x18]
   57000:	91020172 	add	x18, x11, #0x80
   57004:	92401e75 	and	x21, x19, #0xff
   57008:	8b520c14 	add	x20, x0, x18, lsr #3
   5700c:	3dc00284 	ldr	q4, [x20]
   57010:	d3483df4 	ubfx	x20, x15, #8, #8
   57014:	4e083c01 	mov	x1, v0.d[0]
   57018:	4e083c32 	mov	x18, v1.d[0]
   5701c:	9b0c7e52 	mul	x18, x18, x12
   57020:	3cf57903 	ldr	q3, [x8, x21, lsl #4]
   57024:	d3483e75 	ubfx	x21, x19, #8, #8
   57028:	3cf57925 	ldr	q5, [x9, x21, lsl #4]
   5702c:	d3505e75 	ubfx	x21, x19, #16, #8
   57030:	4e257463 	sabd	v3.16b, v3.16b, v5.16b
   57034:	3dc001a5 	ldr	q5, [x13]
   57038:	3dc001c6 	ldr	q6, [x14]
   5703c:	4e0320a3 	tbl	v3.16b, {v5.16b-v6.16b}, v3.16b
   57040:	3d800143 	str	q3, [x10]
   57044:	3cf57903 	ldr	q3, [x8, x21, lsl #4]
   57048:	53187e75 	lsr	w21, w19, #24
   5704c:	3cf469a6 	ldr	q6, [x13, x20]
   57050:	cb1401d4 	sub	x20, x14, x20
   57054:	3cf57925 	ldr	q5, [x9, x21, lsl #4]
   57058:	3dc00687 	ldr	q7, [x20, #16]
   5705c:	d3609e74 	ubfx	x20, x19, #32, #8
   57060:	53187df5 	lsr	w21, w15, #24
   57064:	4e257463 	sabd	v3.16b, v3.16b, v5.16b
   57068:	4e0320c3 	tbl	v3.16b, {v6.16b-v7.16b}, v3.16b
   5706c:	3d800543 	str	q3, [x10, #16]
   57070:	3cf47903 	ldr	q3, [x8, x20, lsl #4]
   57074:	d368be74 	ubfx	x20, x19, #40, #8
   57078:	3cf47925 	ldr	q5, [x9, x20, lsl #4]
   5707c:	cb1501d4 	sub	x20, x14, x21
   57080:	4e257463 	sabd	v3.16b, v3.16b, v5.16b
   57084:	3cf569a5 	ldr	q5, [x13, x21]
   57088:	3dc00a86 	ldr	q6, [x20, #32]
   5708c:	d370de74 	ubfx	x20, x19, #48, #8
   57090:	d378fe73 	lsr	x19, x19, #56
   57094:	d368bdf5 	ubfx	x21, x15, #40, #8
   57098:	d378fdef 	lsr	x15, x15, #56
   5709c:	4e0320a3 	tbl	v3.16b, {v5.16b-v6.16b}, v3.16b
   570a0:	3d800943 	str	q3, [x10, #32]
   570a4:	3cf47903 	ldr	q3, [x8, x20, lsl #4]
   570a8:	3cf37925 	ldr	q5, [x9, x19, lsl #4]
   570ac:	4e183c14 	mov	x20, v0.d[1]
   570b0:	4e183c33 	mov	x19, v1.d[1]
   570b4:	9b0c7e73 	mul	x19, x19, x12
   570b8:	3cf569a0 	ldr	q0, [x13, x21]
   570bc:	cb1501d5 	sub	x21, x14, x21
   570c0:	8b0f01ad 	add	x13, x13, x15
   570c4:	cb0f01ce 	sub	x14, x14, x15
   570c8:	d3505e2f 	ubfx	x15, x17, #16, #8
   570cc:	3dc00ea1 	ldr	q1, [x21, #48]
   570d0:	92401e35 	and	x21, x17, #0xff
   570d4:	4e257463 	sabd	v3.16b, v3.16b, v5.16b
   570d8:	4e032000 	tbl	v0.16b, {v0.16b-v1.16b}, v3.16b
   570dc:	4e205843 	cnt	v3.16b, v2.16b
   570e0:	3d800d40 	str	q0, [x10, #48]
   570e4:	3cf57900 	ldr	q0, [x8, x21, lsl #4]
   570e8:	d3483e35 	ubfx	x21, x17, #8, #8
   570ec:	3dc001a5 	ldr	q5, [x13]
   570f0:	3cc40dc6 	ldr	q6, [x14, #64]!
   570f4:	3cf57921 	ldr	q1, [x9, x21, lsl #4]
   570f8:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   570fc:	4e205881 	cnt	v1.16b, v4.16b
   57100:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   57104:	3d801140 	str	q0, [x10, #64]
   57108:	3cef7900 	ldr	q0, [x8, x15, lsl #4]
   5710c:	53187e2f 	lsr	w15, w17, #24
   57110:	3cef7925 	ldr	q5, [x9, x15, lsl #4]
   57114:	d3483e0f 	ubfx	x15, x16, #8, #8
   57118:	3cef69a6 	ldr	q6, [x13, x15]
   5711c:	cb0f01cf 	sub	x15, x14, x15
   57120:	3dc005e7 	ldr	q7, [x15, #16]
   57124:	d3609e2f 	ubfx	x15, x17, #32, #8
   57128:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   5712c:	4e0020c0 	tbl	v0.16b, {v6.16b-v7.16b}, v0.16b
   57130:	3d801540 	str	q0, [x10, #80]
   57134:	3cef7900 	ldr	q0, [x8, x15, lsl #4]
   57138:	d368be2f 	ubfx	x15, x17, #40, #8
   5713c:	3cef7925 	ldr	q5, [x9, x15, lsl #4]
   57140:	53187e0f 	lsr	w15, w16, #24
   57144:	3cef69a6 	ldr	q6, [x13, x15]
   57148:	cb0f01cf 	sub	x15, x14, x15
   5714c:	3dc009e7 	ldr	q7, [x15, #32]
   57150:	d370de2f 	ubfx	x15, x17, #48, #8
   57154:	d378fe31 	lsr	x17, x17, #56
   57158:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   5715c:	4e0020c0 	tbl	v0.16b, {v6.16b-v7.16b}, v0.16b
   57160:	3d801940 	str	q0, [x10, #96]
   57164:	3cef7900 	ldr	q0, [x8, x15, lsl #4]
   57168:	3cf17925 	ldr	q5, [x9, x17, lsl #4]
   5716c:	d368be0f 	ubfx	x15, x16, #40, #8
   57170:	cb0f01d1 	sub	x17, x14, x15
   57174:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   57178:	3cef69a5 	ldr	q5, [x13, x15]
   5717c:	3dc00e26 	ldr	q6, [x17, #48]
   57180:	d378fe0f 	lsr	x15, x16, #56
   57184:	92401c30 	and	x16, x1, #0xff
   57188:	d3505c31 	ubfx	x17, x1, #16, #8
   5718c:	8b0f01ad 	add	x13, x13, x15
   57190:	cb0f01ce 	sub	x14, x14, x15
   57194:	d3483e4f 	ubfx	x15, x18, #8, #8
   57198:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   5719c:	3d801d40 	str	q0, [x10, #112]
   571a0:	3cf07900 	ldr	q0, [x8, x16, lsl #4]
   571a4:	d3483c30 	ubfx	x16, x1, #8, #8
   571a8:	3dc001a6 	ldr	q6, [x13]
   571ac:	3cf07925 	ldr	q5, [x9, x16, lsl #4]
   571b0:	3cc40dc7 	ldr	q7, [x14, #64]!
   571b4:	53187e50 	lsr	w16, w18, #24
   571b8:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   571bc:	4e0020c0 	tbl	v0.16b, {v6.16b-v7.16b}, v0.16b
   571c0:	3d802140 	str	q0, [x10, #128]
   571c4:	3cf17900 	ldr	q0, [x8, x17, lsl #4]
   571c8:	53187c31 	lsr	w17, w1, #24
   571cc:	3cf17925 	ldr	q5, [x9, x17, lsl #4]
   571d0:	cb0f01d1 	sub	x17, x14, x15
   571d4:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   571d8:	3cef69a5 	ldr	q5, [x13, x15]
   571dc:	3dc00626 	ldr	q6, [x17, #16]
   571e0:	d3609c2f 	ubfx	x15, x1, #32, #8
   571e4:	cb1001d1 	sub	x17, x14, x16
   571e8:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   571ec:	3d802540 	str	q0, [x10, #144]
   571f0:	3cef7900 	ldr	q0, [x8, x15, lsl #4]
   571f4:	d368bc2f 	ubfx	x15, x1, #40, #8
   571f8:	3cef7925 	ldr	q5, [x9, x15, lsl #4]
   571fc:	d368be4f 	ubfx	x15, x18, #40, #8
   57200:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   57204:	3cf069a5 	ldr	q5, [x13, x16]
   57208:	3dc00a26 	ldr	q6, [x17, #32]
   5720c:	d370dc31 	ubfx	x17, x1, #48, #8
   57210:	cb0f01d0 	sub	x16, x14, x15
   57214:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   57218:	3d802940 	str	q0, [x10, #160]
   5721c:	3cf17900 	ldr	q0, [x8, x17, lsl #4]
   57220:	d378fc31 	lsr	x17, x1, #56
   57224:	3cf17925 	ldr	q5, [x9, x17, lsl #4]
   57228:	92401e91 	and	x17, x20, #0xff
   5722c:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   57230:	3cef69a5 	ldr	q5, [x13, x15]
   57234:	3dc00e06 	ldr	q6, [x16, #48]
   57238:	d378fe4f 	lsr	x15, x18, #56
   5723c:	d3505e92 	ubfx	x18, x20, #16, #8
   57240:	53187e70 	lsr	w16, w19, #24
   57244:	8b0f01ad 	add	x13, x13, x15
   57248:	cb0f01ce 	sub	x14, x14, x15
   5724c:	d3483e6f 	ubfx	x15, x19, #8, #8
   57250:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   57254:	3d802d40 	str	q0, [x10, #176]
   57258:	3cf17900 	ldr	q0, [x8, x17, lsl #4]
   5725c:	d3483e91 	ubfx	x17, x20, #8, #8
   57260:	3dc001a6 	ldr	q6, [x13]
   57264:	3cc40dc7 	ldr	q7, [x14, #64]!
   57268:	3cf17925 	ldr	q5, [x9, x17, lsl #4]
   5726c:	cb0f01d1 	sub	x17, x14, x15
   57270:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   57274:	4e0020c0 	tbl	v0.16b, {v6.16b-v7.16b}, v0.16b
   57278:	3d803140 	str	q0, [x10, #192]
   5727c:	3cf27900 	ldr	q0, [x8, x18, lsl #4]
   57280:	53187e92 	lsr	w18, w20, #24
   57284:	3cf27925 	ldr	q5, [x9, x18, lsl #4]
   57288:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   5728c:	3cef69a5 	ldr	q5, [x13, x15]
   57290:	3dc00626 	ldr	q6, [x17, #16]
   57294:	d3609e91 	ubfx	x17, x20, #32, #8
   57298:	cb1001cf 	sub	x15, x14, x16
   5729c:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   572a0:	3d803540 	str	q0, [x10, #208]
   572a4:	3cf17900 	ldr	q0, [x8, x17, lsl #4]
   572a8:	d368be91 	ubfx	x17, x20, #40, #8
   572ac:	3cf17925 	ldr	q5, [x9, x17, lsl #4]
   572b0:	d370de91 	ubfx	x17, x20, #48, #8
   572b4:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   572b8:	3cf069a5 	ldr	q5, [x13, x16]
   572bc:	3dc009e6 	ldr	q6, [x15, #32]
   572c0:	d368be6f 	ubfx	x15, x19, #40, #8
   572c4:	cb0f01d0 	sub	x16, x14, x15
   572c8:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   572cc:	3d803940 	str	q0, [x10, #224]
   572d0:	3cf17900 	ldr	q0, [x8, x17, lsl #4]
   572d4:	d378fe91 	lsr	x17, x20, #56
   572d8:	3cf17925 	ldr	q5, [x9, x17, lsl #4]
   572dc:	4e257400 	sabd	v0.16b, v0.16b, v5.16b
   572e0:	3cef69a5 	ldr	q5, [x13, x15]
   572e4:	3dc00e06 	ldr	q6, [x16, #48]
   572e8:	d378fe6f 	lsr	x15, x19, #56
   572ec:	cb0f01ce 	sub	x14, x14, x15
   572f0:	8b0f01ad 	add	x13, x13, x15
   572f4:	9108016f 	add	x15, x11, #0x200
   572f8:	9104016b 	add	x11, x11, #0x100
   572fc:	910101ce 	add	x14, x14, #0x40
   57300:	4e0020a0 	tbl	v0.16b, {v5.16b-v6.16b}, v0.16b
   57304:	3d803d40 	str	q0, [x10, #240]
   57308:	4ea41c80 	mov	v0.16b, v4.16b
   5730c:	9104014a 	add	x10, x10, #0x100
   57310:	eb0201ff 	cmp	x15, x2
   57314:	54ffe669 	b.ls	56fe0 <pivco::simd::neon::merge_vec_vec_neon+0xa0>  // b.plast
   57318:	b200c3ec 	mov	x12, #0x101010101010101     	// #72340172838076673
   5731c:	4e083c4f 	mov	x15, v2.d[0]
   57320:	4e083c70 	mov	x16, v3.d[0]
   57324:	9b0c7e10 	mul	x16, x16, x12
   57328:	92401df3 	and	x19, x15, #0xff
   5732c:	53187df4 	lsr	w20, w15, #24
   57330:	d3483e11 	ubfx	x17, x16, #8, #8
   57334:	53187e12 	lsr	w18, w16, #24
   57338:	3cf37904 	ldr	q4, [x8, x19, lsl #4]
   5733c:	d3483df3 	ubfx	x19, x15, #8, #8
   57340:	d368be01 	ubfx	x1, x16, #40, #8
   57344:	3cf37925 	ldr	q5, [x9, x19, lsl #4]
   57348:	d3505df3 	ubfx	x19, x15, #16, #8
   5734c:	4e257484 	sabd	v4.16b, v4.16b, v5.16b
   57350:	3dc001a5 	ldr	q5, [x13]
   57354:	3dc001c6 	ldr	q6, [x14]
   57358:	4e0420a4 	tbl	v4.16b, {v5.16b-v6.16b}, v4.16b
   5735c:	3d800144 	str	q4, [x10]
   57360:	3cf37904 	ldr	q4, [x8, x19, lsl #4]
   57364:	3cf47925 	ldr	q5, [x9, x20, lsl #4]
   57368:	cb1101d3 	sub	x19, x14, x17
   5736c:	4e257484 	sabd	v4.16b, v4.16b, v5.16b
   57370:	3cf169a5 	ldr	q5, [x13, x17]
   57374:	3dc00666 	ldr	q6, [x19, #16]
   57378:	d3609df3 	ubfx	x19, x15, #32, #8
   5737c:	cb1201d1 	sub	x17, x14, x18
   57380:	4e0420a4 	tbl	v4.16b, {v5.16b-v6.16b}, v4.16b
   57384:	3d800544 	str	q4, [x10, #16]
   57388:	3cf37904 	ldr	q4, [x8, x19, lsl #4]
   5738c:	d368bdf3 	ubfx	x19, x15, #40, #8
   57390:	3cf37925 	ldr	q5, [x9, x19, lsl #4]
   57394:	4e257484 	sabd	v4.16b, v4.16b, v5.16b
   57398:	3cf269a5 	ldr	q5, [x13, x18]
   5739c:	3dc00a26 	ldr	q6, [x17, #32]
   573a0:	d370ddf2 	ubfx	x18, x15, #48, #8
   573a4:	d378fdef 	lsr	x15, x15, #56
   573a8:	cb0101d1 	sub	x17, x14, x1
   573ac:	4e0420a4 	tbl	v4.16b, {v5.16b-v6.16b}, v4.16b
   573b0:	3d800944 	str	q4, [x10, #32]
   573b4:	3cf27904 	ldr	q4, [x8, x18, lsl #4]
   573b8:	3cef7925 	ldr	q5, [x9, x15, lsl #4]
   573bc:	d378fe0f 	lsr	x15, x16, #56
   573c0:	cb0f01ce 	sub	x14, x14, x15
   573c4:	4e257484 	sabd	v4.16b, v4.16b, v5.16b
   573c8:	3ce169a5 	ldr	q5, [x13, x1]
   573cc:	3dc00e26 	ldr	q6, [x17, #48]
   573d0:	8b0f01ad 	add	x13, x13, x15
   573d4:	4e183c4f 	mov	x15, v2.d[1]
   573d8:	4e183c70 	mov	x16, v3.d[1]
   573dc:	9b0c7e10 	mul	x16, x16, x12
   573e0:	92401de1 	and	x1, x15, #0xff
   573e4:	d3505df3 	ubfx	x19, x15, #16, #8
   573e8:	53187df4 	lsr	w20, w15, #24
   573ec:	d3483e11 	ubfx	x17, x16, #8, #8
   573f0:	53187e12 	lsr	w18, w16, #24
   573f4:	4e0420a4 	tbl	v4.16b, {v5.16b-v6.16b}, v4.16b
   573f8:	3d800d44 	str	q4, [x10, #48]
   573fc:	3ce17902 	ldr	q2, [x8, x1, lsl #4]
   57400:	d3483de1 	ubfx	x1, x15, #8, #8
   57404:	3ce17923 	ldr	q3, [x9, x1, lsl #4]
   57408:	d368be01 	ubfx	x1, x16, #40, #8
   5740c:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   57410:	3dc001a3 	ldr	q3, [x13]
   57414:	3cc40dc4 	ldr	q4, [x14, #64]!
   57418:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   5741c:	3d801142 	str	q2, [x10, #64]
   57420:	3cf37902 	ldr	q2, [x8, x19, lsl #4]
   57424:	3cf47923 	ldr	q3, [x9, x20, lsl #4]
   57428:	cb1101d3 	sub	x19, x14, x17
   5742c:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   57430:	3cf169a3 	ldr	q3, [x13, x17]
   57434:	3dc00664 	ldr	q4, [x19, #16]
   57438:	d3609df3 	ubfx	x19, x15, #32, #8
   5743c:	cb1201d1 	sub	x17, x14, x18
   57440:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   57444:	3d801542 	str	q2, [x10, #80]
   57448:	3cf37902 	ldr	q2, [x8, x19, lsl #4]
   5744c:	d368bdf3 	ubfx	x19, x15, #40, #8
   57450:	3cf37923 	ldr	q3, [x9, x19, lsl #4]
   57454:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   57458:	3cf269a3 	ldr	q3, [x13, x18]
   5745c:	3dc00a24 	ldr	q4, [x17, #32]
   57460:	d370ddf2 	ubfx	x18, x15, #48, #8
   57464:	d378fdef 	lsr	x15, x15, #56
   57468:	cb0101d1 	sub	x17, x14, x1
   5746c:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   57470:	3d801942 	str	q2, [x10, #96]
   57474:	3cf27902 	ldr	q2, [x8, x18, lsl #4]
   57478:	3cef7923 	ldr	q3, [x9, x15, lsl #4]
   5747c:	d378fe0f 	lsr	x15, x16, #56
   57480:	cb0f01ce 	sub	x14, x14, x15
   57484:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   57488:	3ce169a3 	ldr	q3, [x13, x1]
   5748c:	3dc00e24 	ldr	q4, [x17, #48]
   57490:	8b0f01ad 	add	x13, x13, x15
   57494:	4e083c0f 	mov	x15, v0.d[0]
   57498:	4e083c30 	mov	x16, v1.d[0]
   5749c:	9b0c7e10 	mul	x16, x16, x12
   574a0:	92401de1 	and	x1, x15, #0xff
   574a4:	d3505df3 	ubfx	x19, x15, #16, #8
   574a8:	53187df4 	lsr	w20, w15, #24
   574ac:	d3483e11 	ubfx	x17, x16, #8, #8
   574b0:	53187e12 	lsr	w18, w16, #24
   574b4:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   574b8:	3d801d42 	str	q2, [x10, #112]
   574bc:	3ce17902 	ldr	q2, [x8, x1, lsl #4]
   574c0:	d3483de1 	ubfx	x1, x15, #8, #8
   574c4:	3ce17923 	ldr	q3, [x9, x1, lsl #4]
   574c8:	d368be01 	ubfx	x1, x16, #40, #8
   574cc:	d378fe10 	lsr	x16, x16, #56
   574d0:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   574d4:	3dc001a3 	ldr	q3, [x13]
   574d8:	3cc40dc4 	ldr	q4, [x14, #64]!
   574dc:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   574e0:	3d802142 	str	q2, [x10, #128]
   574e4:	3cf37902 	ldr	q2, [x8, x19, lsl #4]
   574e8:	3cf47923 	ldr	q3, [x9, x20, lsl #4]
   574ec:	cb1101d3 	sub	x19, x14, x17
   574f0:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   574f4:	3cf169a3 	ldr	q3, [x13, x17]
   574f8:	3dc00664 	ldr	q4, [x19, #16]
   574fc:	d3609df3 	ubfx	x19, x15, #32, #8
   57500:	cb1201d1 	sub	x17, x14, x18
   57504:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   57508:	3d802542 	str	q2, [x10, #144]
   5750c:	3cf37902 	ldr	q2, [x8, x19, lsl #4]
   57510:	d368bdf3 	ubfx	x19, x15, #40, #8
   57514:	3cf37923 	ldr	q3, [x9, x19, lsl #4]
   57518:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   5751c:	3cf269a3 	ldr	q3, [x13, x18]
   57520:	3dc00a24 	ldr	q4, [x17, #32]
   57524:	d370ddf2 	ubfx	x18, x15, #48, #8
   57528:	d378fdef 	lsr	x15, x15, #56
   5752c:	cb0101d1 	sub	x17, x14, x1
   57530:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   57534:	3d802942 	str	q2, [x10, #160]
   57538:	3cf27902 	ldr	q2, [x8, x18, lsl #4]
   5753c:	3cef7923 	ldr	q3, [x9, x15, lsl #4]
   57540:	8b1001af 	add	x15, x13, x16
   57544:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   57548:	3ce169a3 	ldr	q3, [x13, x1]
   5754c:	3dc00e24 	ldr	q4, [x17, #48]
   57550:	cb1001cd 	sub	x13, x14, x16
   57554:	4e183c0e 	mov	x14, v0.d[1]
   57558:	4e183c30 	mov	x16, v1.d[1]
   5755c:	9b0c7e10 	mul	x16, x16, x12
   57560:	92401dd2 	and	x18, x14, #0xff
   57564:	d3505dc1 	ubfx	x1, x14, #16, #8
   57568:	53187dd3 	lsr	w19, w14, #24
   5756c:	d3483e0c 	ubfx	x12, x16, #8, #8
   57570:	53187e11 	lsr	w17, w16, #24
   57574:	4e022062 	tbl	v2.16b, {v3.16b-v4.16b}, v2.16b
   57578:	3d802d42 	str	q2, [x10, #176]
   5757c:	3cf27900 	ldr	q0, [x8, x18, lsl #4]
   57580:	d3483dd2 	ubfx	x18, x14, #8, #8
   57584:	3cf27921 	ldr	q1, [x9, x18, lsl #4]
   57588:	d368be12 	ubfx	x18, x16, #40, #8
   5758c:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57590:	3dc001e1 	ldr	q1, [x15]
   57594:	3cc40da2 	ldr	q2, [x13, #64]!
   57598:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   5759c:	3d803140 	str	q0, [x10, #192]
   575a0:	3ce17900 	ldr	q0, [x8, x1, lsl #4]
   575a4:	3cf37921 	ldr	q1, [x9, x19, lsl #4]
   575a8:	cb0c01a1 	sub	x1, x13, x12
   575ac:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   575b0:	3cec69e1 	ldr	q1, [x15, x12]
   575b4:	3dc00422 	ldr	q2, [x1, #16]
   575b8:	d3609dc1 	ubfx	x1, x14, #32, #8
   575bc:	cb1101ac 	sub	x12, x13, x17
   575c0:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   575c4:	3d803540 	str	q0, [x10, #208]
   575c8:	3ce17900 	ldr	q0, [x8, x1, lsl #4]
   575cc:	d368bdc1 	ubfx	x1, x14, #40, #8
   575d0:	3ce17921 	ldr	q1, [x9, x1, lsl #4]
   575d4:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   575d8:	3cf169e1 	ldr	q1, [x15, x17]
   575dc:	3dc00982 	ldr	q2, [x12, #32]
   575e0:	d370ddd1 	ubfx	x17, x14, #48, #8
   575e4:	d378fdce 	lsr	x14, x14, #56
   575e8:	cb1201ac 	sub	x12, x13, x18
   575ec:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   575f0:	3d803940 	str	q0, [x10, #224]
   575f4:	3cf17900 	ldr	q0, [x8, x17, lsl #4]
   575f8:	3cee7921 	ldr	q1, [x9, x14, lsl #4]
   575fc:	d378fe0e 	lsr	x14, x16, #56
   57600:	cb0e01ad 	sub	x13, x13, x14
   57604:	910101ad 	add	x13, x13, #0x40
   57608:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   5760c:	3cf269e1 	ldr	q1, [x15, x18]
   57610:	3dc00d82 	ldr	q2, [x12, #48]
   57614:	8b0e01ec 	add	x12, x15, x14
   57618:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   5761c:	3d803d40 	str	q0, [x10, #240]
   57620:	9104014a 	add	x10, x10, #0x100
   57624:	9101016e 	add	x14, x11, #0x40
   57628:	eb0201df 	cmp	x14, x2
   5762c:	54000fe8 	b.hi	57828 <pivco::simd::neon::merge_vec_vec_neon+0x8e8>  // b.pmore
   57630:	d343fd6e 	lsr	x14, x11, #3
   57634:	b200c3f0 	mov	x16, #0x101010101010101     	// #72340172838076673
   57638:	9102016b 	add	x11, x11, #0x80
   5763c:	8b0e000f 	add	x15, x0, x14
   57640:	f94001f2 	ldr	x18, [x15]
   57644:	fd4001e0 	ldr	d0, [x15]
   57648:	0e205800 	cnt	v0.8b, v0.8b
   5764c:	9e66000f 	fmov	x15, d0
   57650:	9b107de1 	mul	x1, x15, x16
   57654:	eb02017f 	cmp	x11, x2
   57658:	540000a8 	b.hi	5766c <pivco::simd::neon::merge_vec_vec_neon+0x72c>  // b.pmore
   5765c:	8b0200eb 	add	x11, x7, x2
   57660:	d102016f 	sub	x15, x11, #0x80
   57664:	eb0f015f 	cmp	x10, x15
   57668:	54000089 	b.ls	57678 <pivco::simd::neon::merge_vec_vec_neon+0x738>  // b.plast
   5766c:	aa0103eb 	mov	x11, x1
   57670:	aa1203ee 	mov	x14, x18
   57674:	1400003d 	b	57768 <pivco::simd::neon::merge_vec_vec_neon+0x828>
   57678:	8b0001cb 	add	x11, x14, x0
   5767c:	91002173 	add	x19, x11, #0x8
   57680:	aa1303f1 	mov	x17, x19
   57684:	f840862e 	ldr	x14, [x17], #8
   57688:	fd400260 	ldr	d0, [x19]
   5768c:	0e205800 	cnt	v0.8b, v0.8b
   57690:	92401e55 	and	x21, x18, #0xff
   57694:	d3505e56 	ubfx	x22, x18, #16, #8
   57698:	d3483c33 	ubfx	x19, x1, #8, #8
   5769c:	53187c34 	lsr	w20, w1, #24
   576a0:	9e66000b 	fmov	x11, d0
   576a4:	3cf57900 	ldr	q0, [x8, x21, lsl #4]
   576a8:	d3483e55 	ubfx	x21, x18, #8, #8
   576ac:	3cf57921 	ldr	q1, [x9, x21, lsl #4]
   576b0:	cb1301b5 	sub	x21, x13, x19
   576b4:	9b107d6b 	mul	x11, x11, x16
   576b8:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   576bc:	3dc00181 	ldr	q1, [x12]
   576c0:	3dc001a2 	ldr	q2, [x13]
   576c4:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   576c8:	3d800140 	str	q0, [x10]
   576cc:	3cf67900 	ldr	q0, [x8, x22, lsl #4]
   576d0:	53187e56 	lsr	w22, w18, #24
   576d4:	3cf67921 	ldr	q1, [x9, x22, lsl #4]
   576d8:	d3609e56 	ubfx	x22, x18, #32, #8
   576dc:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   576e0:	3cf36981 	ldr	q1, [x12, x19]
   576e4:	3dc006a2 	ldr	q2, [x21, #16]
   576e8:	cb1401b5 	sub	x21, x13, x20
   576ec:	d368bc33 	ubfx	x19, x1, #40, #8
   576f0:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   576f4:	3d800540 	str	q0, [x10, #16]
   576f8:	3cf67900 	ldr	q0, [x8, x22, lsl #4]
   576fc:	d368be56 	ubfx	x22, x18, #40, #8
   57700:	3cf67921 	ldr	q1, [x9, x22, lsl #4]
   57704:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57708:	3cf46981 	ldr	q1, [x12, x20]
   5770c:	3dc00aa2 	ldr	q2, [x21, #32]
   57710:	d370de55 	ubfx	x21, x18, #48, #8
   57714:	d378fe52 	lsr	x18, x18, #56
   57718:	cb1301b4 	sub	x20, x13, x19
   5771c:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57720:	3d800940 	str	q0, [x10, #32]
   57724:	3cf57900 	ldr	q0, [x8, x21, lsl #4]
   57728:	3cf27921 	ldr	q1, [x9, x18, lsl #4]
   5772c:	d378fc32 	lsr	x18, x1, #56
   57730:	aa0b03e1 	mov	x1, x11
   57734:	cb1201ad 	sub	x13, x13, x18
   57738:	910101ad 	add	x13, x13, #0x40
   5773c:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57740:	3cf36981 	ldr	q1, [x12, x19]
   57744:	3dc00e82 	ldr	q2, [x20, #48]
   57748:	8b12018c 	add	x12, x12, x18
   5774c:	aa1103f3 	mov	x19, x17
   57750:	aa0e03f2 	mov	x18, x14
   57754:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57758:	3d800d40 	str	q0, [x10, #48]
   5775c:	9101014a 	add	x10, x10, #0x40
   57760:	eb0f015f 	cmp	x10, x15
   57764:	54fff909 	b.ls	57684 <pivco::simd::neon::merge_vec_vec_neon+0x744>  // b.plast
   57768:	92401dd2 	and	x18, x14, #0xff
   5776c:	53187dc1 	lsr	w1, w14, #24
   57770:	d3483d6f 	ubfx	x15, x11, #8, #8
   57774:	53187d70 	lsr	w16, w11, #24
   57778:	d368bd71 	ubfx	x17, x11, #40, #8
   5777c:	d378fd6b 	lsr	x11, x11, #56
   57780:	3cf27900 	ldr	q0, [x8, x18, lsl #4]
   57784:	d3483dd2 	ubfx	x18, x14, #8, #8
   57788:	3cf27921 	ldr	q1, [x9, x18, lsl #4]
   5778c:	d3505dd2 	ubfx	x18, x14, #16, #8
   57790:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57794:	3dc00181 	ldr	q1, [x12]
   57798:	3dc001a2 	ldr	q2, [x13]
   5779c:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   577a0:	3d800140 	str	q0, [x10]
   577a4:	3cf27900 	ldr	q0, [x8, x18, lsl #4]
   577a8:	3ce17921 	ldr	q1, [x9, x1, lsl #4]
   577ac:	cb0f01b2 	sub	x18, x13, x15
   577b0:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   577b4:	3cef6981 	ldr	q1, [x12, x15]
   577b8:	3dc00642 	ldr	q2, [x18, #16]
   577bc:	d3609dd2 	ubfx	x18, x14, #32, #8
   577c0:	cb1001af 	sub	x15, x13, x16
   577c4:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   577c8:	3d800540 	str	q0, [x10, #16]
   577cc:	3cf27900 	ldr	q0, [x8, x18, lsl #4]
   577d0:	d368bdd2 	ubfx	x18, x14, #40, #8
   577d4:	3cf27921 	ldr	q1, [x9, x18, lsl #4]
   577d8:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   577dc:	3cf06981 	ldr	q1, [x12, x16]
   577e0:	3dc009e2 	ldr	q2, [x15, #32]
   577e4:	d370ddd0 	ubfx	x16, x14, #48, #8
   577e8:	d378fdce 	lsr	x14, x14, #56
   577ec:	cb1101af 	sub	x15, x13, x17
   577f0:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   577f4:	3d800940 	str	q0, [x10, #32]
   577f8:	3cf07900 	ldr	q0, [x8, x16, lsl #4]
   577fc:	3cee7921 	ldr	q1, [x9, x14, lsl #4]
   57800:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   57804:	3cf16981 	ldr	q1, [x12, x17]
   57808:	3dc00de2 	ldr	q2, [x15, #48]
   5780c:	8b0b018c 	add	x12, x12, x11
   57810:	cb0b01ab 	sub	x11, x13, x11
   57814:	9101016d 	add	x13, x11, #0x40
   57818:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   5781c:	3d800d40 	str	q0, [x10, #48]
   57820:	9101014a 	add	x10, x10, #0x40
   57824:	cb07014b 	sub	x11, x10, x7
   57828:	9100416e 	add	x14, x11, #0x10
   5782c:	eb0201df 	cmp	x14, x2
   57830:	54000328 	b.hi	57894 <pivco::simd::neon::merge_vec_vec_neon+0x954>  // b.pmore
   57834:	d000040e 	adrp	x14, d9000 <pivco::simd::COMPRESS_RIGHT_TAB+0x140>
   57838:	911c0dce 	add	x14, x14, #0x703
   5783c:	d503201f 	nop
   57840:	d343fd6f 	lsr	x15, x11, #3
   57844:	786f680f 	ldrh	w15, [x0, x15]
   57848:	92401df0 	and	x16, x15, #0xff
   5784c:	d348fdef 	lsr	x15, x15, #8
   57850:	3cf07900 	ldr	q0, [x8, x16, lsl #4]
   57854:	3cef7921 	ldr	q1, [x9, x15, lsl #4]
   57858:	4e217400 	sabd	v0.16b, v0.16b, v1.16b
   5785c:	3dc00181 	ldr	q1, [x12]
   57860:	3dc001a2 	ldr	q2, [x13]
   57864:	4e002020 	tbl	v0.16b, {v1.16b-v2.16b}, v0.16b
   57868:	3c810540 	str	q0, [x10], #16
   5786c:	387069d0 	ldrb	w16, [x14, x16]
   57870:	386f69cf 	ldrb	w15, [x14, x15]
   57874:	8b1001ef 	add	x15, x15, x16
   57878:	cb0f01ad 	sub	x13, x13, x15
   5787c:	8b0f018c 	add	x12, x12, x15
   57880:	9100816f 	add	x15, x11, #0x20
   57884:	9100416b 	add	x11, x11, #0x10
   57888:	910041ad 	add	x13, x13, #0x10
   5788c:	eb0201ff 	cmp	x15, x2
   57890:	54fffd89 	b.ls	57840 <pivco::simd::neon::merge_vec_vec_neon+0x900>  // b.plast
   57894:	91002169 	add	x9, x11, #0x8
   57898:	eb02013f 	cmp	x9, x2
   5789c:	54000248 	b.hi	578e4 <pivco::simd::neon::merge_vec_vec_neon+0x9a4>  // b.pmore
   578a0:	d343fd6b 	lsr	x11, x11, #3
   578a4:	fd4001a1 	ldr	d1, [x13]
   578a8:	fd400180 	ldr	d0, [x12]
   578ac:	386b680b 	ldrb	w11, [x0, x11]
   578b0:	3ceb7902 	ldr	q2, [x8, x11, lsl #4]
   578b4:	b0000368 	adrp	x8, c4000 <anon.32570149507152b9e7b7abfd5ac53bba.82.llvm.2278513426809809624+0x2c93>
   578b8:	3dc27903 	ldr	q3, [x8, #2528]
   578bc:	d0000408 	adrp	x8, d9000 <pivco::simd::COMPRESS_RIGHT_TAB+0x140>
   578c0:	911c0d08 	add	x8, x8, #0x703
   578c4:	4e237442 	sabd	v2.16b, v2.16b, v3.16b
   578c8:	4e022000 	tbl	v0.16b, {v0.16b-v1.16b}, v2.16b
   578cc:	fd000140 	str	d0, [x10]
   578d0:	386b6908 	ldrb	w8, [x8, x11]
   578d4:	aa0903eb 	mov	x11, x9
   578d8:	8b08018c 	add	x12, x12, x8
   578dc:	cb0801a8 	sub	x8, x13, x8
   578e0:	9100210d 	add	x13, x8, #0x8
   578e4:	cb050188 	sub	x8, x12, x5
   578e8:	eb02017f 	cmp	x11, x2
   578ec:	a9424ff4 	ldp	x20, x19, [sp, #32]
   578f0:	a94157f6 	ldp	x22, x21, [sp, #16]
   578f4:	a8c37bfd 	ldp	x29, x30, [sp], #48
   578f8:	54000502 	b.cs	57998 <pivco::simd::neon::merge_vec_vec_neon+0xa58>  // b.hs, b.nlast
   578fc:	cb0301a9 	sub	x9, x13, x3
   57900:	14000007 	b	5791c <pivco::simd::neon::merge_vec_vec_neon+0x9dc>
   57904:	386868aa 	ldrb	w10, [x5, x8]
   57908:	382b68ea 	strb	w10, [x7, x11]
   5790c:	91000508 	add	x8, x8, #0x1
   57910:	9100056b 	add	x11, x11, #0x1
   57914:	eb0b005f 	cmp	x2, x11
   57918:	54000400 	b.eq	57998 <pivco::simd::neon::merge_vec_vec_neon+0xa58>  // b.none
   5791c:	d343fd6a 	lsr	x10, x11, #3
   57920:	1200096c 	and	w12, w11, #0x7
   57924:	386a680a 	ldrb	w10, [x0, x10]
   57928:	1acc254a 	lsr	w10, w10, w12
   5792c:	360001aa 	tbz	w10, #0, 57960 <pivco::simd::neon::merge_vec_vec_neon+0xa20>
   57930:	eb06011f 	cmp	x8, x6
   57934:	54fffe83 	b.cc	57904 <pivco::simd::neon::merge_vec_vec_neon+0x9c4>  // b.lo, b.ul, b.last
   57938:	382b68ff 	strb	wzr, [x7, x11]
   5793c:	91000508 	add	x8, x8, #0x1
   57940:	9100056b 	add	x11, x11, #0x1
   57944:	eb0b005f 	cmp	x2, x11
   57948:	54fffea1 	b.ne	5791c <pivco::simd::neon::merge_vec_vec_neon+0x9dc>  // b.any
   5794c:	14000013 	b	57998 <pivco::simd::neon::merge_vec_vec_neon+0xa58>
   57950:	d503201f 	nop
   57954:	d503201f 	nop
   57958:	d503201f 	nop
   5795c:	d503201f 	nop
   57960:	eb04013f 	cmp	x9, x4
   57964:	54000102 	b.cs	57984 <pivco::simd::neon::merge_vec_vec_neon+0xa44>  // b.hs, b.nlast
   57968:	3869686a 	ldrb	w10, [x3, x9]
   5796c:	91000529 	add	x9, x9, #0x1
   57970:	382b68ea 	strb	w10, [x7, x11]
   57974:	9100056b 	add	x11, x11, #0x1
   57978:	eb0b005f 	cmp	x2, x11
   5797c:	54fffd01 	b.ne	5791c <pivco::simd::neon::merge_vec_vec_neon+0x9dc>  // b.any
   57980:	14000006 	b	57998 <pivco::simd::neon::merge_vec_vec_neon+0xa58>
   57984:	91000529 	add	x9, x9, #0x1
   57988:	382b68ff 	strb	wzr, [x7, x11]
   5798c:	9100056b 	add	x11, x11, #0x1
   57990:	eb0b005f 	cmp	x2, x11
   57994:	54fffc41 	b.ne	5791c <pivco::simd::neon::merge_vec_vec_neon+0x9dc>  // b.any
   57998:	aa0803e0 	mov	x0, x8
   5799c:	d65f03c0 	ret
   579a0:	17fee4b8 	b	10c80 <pivco::simd::neon::merge_vec_vec_neon_checked>
   579a4:	d503201f 	nop
   579a8:	d503201f 	nop
   579ac:	d503201f 	nop
   579b0:	d503201f 	nop
   579b4:	d503201f 	nop
   579b8:	d503201f 	nop
   579bc:	d503201f 	nop
