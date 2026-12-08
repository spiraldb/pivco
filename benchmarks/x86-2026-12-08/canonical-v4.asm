000000000007dad0 <pivco::simd::x86_512::decode_canonical_nibbles_avx512>:
   7dad0:	55                   	push   rbp
   7dad1:	48 89 e5             	mov    rbp,rsp
   7dad4:	62 f1 fe 48 6f 0f    	vmovdqu64 zmm1,ZMMWORD PTR [rdi]
   7dada:	62 f2 7d 48 58 05 64 	vpbroadcastd zmm0,DWORD PTR [rip+0xfffffffffff94c64]        # 12748 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x5fa>
   7dae1:	4c f9 ff 
   7dae4:	62 f1 65 48 71 d1 04 	vpsrlw zmm3,zmm1,0x4
   7daeb:	62 f1 f5 48 db d0    	vpandq zmm2,zmm1,zmm0
   7daf1:	62 f1 e5 48 db c8    	vpandq zmm1,zmm3,zmm0
   7daf7:	62 f1 6d 48 60 d9    	vpunpcklbw zmm3,zmm2,zmm1
   7dafd:	62 f1 fd 48 6f 2d f9 	vmovdqa64 zmm5,ZMMWORD PTR [rip+0xfffffffffff9f5f9]        # 1d100 <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.57516074650921573+0x1292>
   7db04:	f5 f9 ff 
   7db07:	62 f1 6d 48 68 e1    	vpunpckhbw zmm4,zmm2,zmm1
   7db0d:	62 f1 fd 48 6f f3    	vmovdqa64 zmm6,zmm3
   7db13:	62 f2 d5 48 7e f4    	vpermt2q zmm6,zmm5,zmm4
   7db19:	62 f1 fe 48 7f 36    	vmovdqu64 ZMMWORD PTR [rsi],zmm6
   7db1f:	62 f1 fd 48 6f 35 17 	vmovdqa64 zmm6,ZMMWORD PTR [rip+0xfffffffffff9f617]        # 1d140 <anon.9c2fa047014653a4dd4e8b50de0884b6.26.llvm.57516074650921573+0x12d2>
   7db26:	f6 f9 ff 
   7db29:	62 f2 cd 48 7e dc    	vpermt2q zmm3,zmm6,zmm4
   7db2f:	62 f1 fe 48 7f 5e 01 	vmovdqu64 ZMMWORD PTR [rsi+0x40],zmm3
   7db36:	62 f1 fe 48 6f 5f 01 	vmovdqu64 zmm3,ZMMWORD PTR [rdi+0x40]
   7db3d:	62 f1 45 48 71 d3 04 	vpsrlw zmm7,zmm3,0x4
   7db44:	62 f1 e5 48 db e0    	vpandq zmm4,zmm3,zmm0
   7db4a:	62 f1 c5 48 db d8    	vpandq zmm3,zmm7,zmm0
   7db50:	62 f1 5d 48 60 fb    	vpunpcklbw zmm7,zmm4,zmm3
   7db56:	62 71 5d 48 68 c3    	vpunpckhbw zmm8,zmm4,zmm3
   7db5c:	62 d2 c5 48 76 e8    	vpermi2q zmm5,zmm7,zmm8
   7db62:	62 f1 fe 48 7f 6e 02 	vmovdqu64 ZMMWORD PTR [rsi+0x80],zmm5
   7db69:	62 d2 cd 48 7e f8    	vpermt2q zmm7,zmm6,zmm8
   7db6f:	62 f1 fe 48 7f 7e 03 	vmovdqu64 ZMMWORD PTR [rsi+0xc0],zmm7
   7db76:	62 f2 6e 48 26 c2    	vptestnmb k0,zmm2,zmm2
   7db7c:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7db81:	62 f2 76 48 26 c1    	vptestnmb k0,zmm1,zmm1
   7db87:	62 72 7d 48 58 15 2f 	vpbroadcastd zmm10,DWORD PTR [rip+0xfffffffffff94b2f]        # 126c0 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x572>
   7db8e:	4b f9 ff 
   7db91:	62 d1 6d 48 74 ca    	vpcmpeqb k1,zmm2,zmm10
   7db97:	62 f2 7d 48 58 35 fb 	vpbroadcastd zmm6,DWORD PTR [rip+0xfffffffffff94bfb]        # 1279c <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x64e>
   7db9e:	4b f9 ff 
   7dba1:	62 72 7d 48 58 05 29 	vpbroadcastd zmm8,DWORD PTR [rip+0xfffffffffff94c29]        # 127d4 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x686>
   7dba8:	4c f9 ff 
   7dbab:	62 f2 7d 48 58 2d e3 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff94be3]        # 12798 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x64a>
   7dbb2:	4b f9 ff 
   7dbb5:	62 f2 7d 48 58 3d 39 	vpbroadcastd zmm7,DWORD PTR [rip+0xfffffffffff94b39]        # 126f8 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x5aa>
   7dbbc:	4b f9 ff 
   7dbbf:	62 f1 6d 48 74 d6    	vpcmpeqb k2,zmm2,zmm6
   7dbc5:	62 72 7d 48 58 1d 75 	vpbroadcastd zmm11,DWORD PTR [rip+0xfffffffffff94b75]        # 12744 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x5f6>
   7dbcc:	4b f9 ff 
   7dbcf:	62 e2 7d 48 58 15 63 	vpbroadcastd zmm18,DWORD PTR [rip+0xfffffffffff94b63]        # 1273c <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x5ee>
   7dbd6:	4b f9 ff 
   7dbd9:	62 b1 6d 48 74 da    	vpcmpeqb k3,zmm2,zmm18
   7dbdf:	c4 e1 fb 93 cb       	kmovq  rcx,k3
   7dbe4:	62 d1 6d 48 74 db    	vpcmpeqb k3,zmm2,zmm11
   7dbea:	c4 61 f9 6e c9       	vmovq  xmm9,rcx
   7dbef:	c4 e1 fb 93 cb       	kmovq  rcx,k3
   7dbf4:	62 f1 6d 48 74 df    	vpcmpeqb k3,zmm2,zmm7
   7dbfa:	c4 61 f9 6e e1       	vmovq  xmm12,rcx
   7dbff:	c4 e1 fb 93 cb       	kmovq  rcx,k3
   7dc04:	62 f1 6d 48 74 dd    	vpcmpeqb k3,zmm2,zmm5
   7dc0a:	c4 61 f9 6e e9       	vmovq  xmm13,rcx
   7dc0f:	c4 e1 fb 93 cb       	kmovq  rcx,k3
   7dc14:	62 d1 6d 48 74 d8    	vpcmpeqb k3,zmm2,zmm8
   7dc1a:	c4 61 f9 6e f9       	vmovq  xmm15,rcx
   7dc1f:	c4 e1 fb 93 cb       	kmovq  rcx,k3
   7dc24:	c4 61 f9 6e f1       	vmovq  xmm14,rcx
   7dc29:	c4 e1 fb 93 ca       	kmovq  rcx,k2
   7dc2e:	62 e1 fd 08 6e c1    	vmovq  xmm16,rcx
   7dc34:	c4 e1 fb 93 c9       	kmovq  rcx,k1
   7dc39:	62 e1 fd 08 6e c9    	vmovq  xmm17,rcx
   7dc3f:	c4 e1 fb 93 f0       	kmovq  rsi,k0
   7dc44:	62 f2 5e 48 26 c4    	vptestnmb k0,zmm4,zmm4
   7dc4a:	62 d1 75 48 74 ca    	vpcmpeqb k1,zmm1,zmm10
   7dc50:	62 f1 75 48 74 d6    	vpcmpeqb k2,zmm1,zmm6
   7dc56:	62 b1 75 48 74 da    	vpcmpeqb k3,zmm1,zmm18
   7dc5c:	62 e1 fd 08 6e d8    	vmovq  xmm19,rax
   7dc62:	c4 e1 fb 93 c3       	kmovq  rax,k3
   7dc67:	62 d1 75 48 74 db    	vpcmpeqb k3,zmm1,zmm11
   7dc6d:	62 e1 fd 08 6e e0    	vmovq  xmm20,rax
   7dc73:	c4 e1 fb 93 c3       	kmovq  rax,k3
   7dc78:	62 f1 75 48 74 df    	vpcmpeqb k3,zmm1,zmm7
   7dc7e:	62 e1 fd 08 6e e8    	vmovq  xmm21,rax
   7dc84:	c4 e1 fb 93 c3       	kmovq  rax,k3
   7dc89:	62 f1 75 48 74 dd    	vpcmpeqb k3,zmm1,zmm5
   7dc8f:	62 e1 fd 08 6e f0    	vmovq  xmm22,rax
   7dc95:	c4 e1 fb 93 c3       	kmovq  rax,k3
   7dc9a:	62 d1 75 48 74 d8    	vpcmpeqb k3,zmm1,zmm8
   7dca0:	62 e1 fd 08 6e f8    	vmovq  xmm23,rax
   7dca6:	c4 e1 fb 93 c3       	kmovq  rax,k3
   7dcab:	62 61 fd 08 6e c0    	vmovq  xmm24,rax
   7dcb1:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dcb6:	62 61 fd 08 6e c8    	vmovq  xmm25,rax
   7dcbc:	c4 e1 fb 93 c1       	kmovq  rax,k1
   7dcc1:	62 61 fd 08 6e d0    	vmovq  xmm26,rax
   7dcc7:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7dccc:	62 f2 66 48 26 cb    	vptestnmb k1,zmm3,zmm3
   7dcd2:	62 d1 5d 48 74 da    	vpcmpeqb k3,zmm4,zmm10
   7dcd8:	62 d1 65 48 74 c2    	vpcmpeqb k0,zmm3,zmm10
   7dcde:	62 b1 5d 48 74 d2    	vpcmpeqb k2,zmm4,zmm18
   7dce4:	c4 61 f9 6e d6       	vmovq  xmm10,rsi
   7dce9:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dcee:	62 d1 5d 48 74 d3    	vpcmpeqb k2,zmm4,zmm11
   7dcf4:	62 61 fd 08 6e d8    	vmovq  xmm27,rax
   7dcfa:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dcff:	62 f1 5d 48 74 d7    	vpcmpeqb k2,zmm4,zmm7
   7dd05:	62 61 fd 08 6e e0    	vmovq  xmm28,rax
   7dd0b:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dd10:	62 f1 5d 48 74 d5    	vpcmpeqb k2,zmm4,zmm5
   7dd16:	62 61 fd 08 6e e8    	vmovq  xmm29,rax
   7dd1c:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dd21:	62 d1 5d 48 74 d0    	vpcmpeqb k2,zmm4,zmm8
   7dd27:	62 61 fd 08 6e f0    	vmovq  xmm30,rax
   7dd2d:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dd32:	62 f1 5d 48 74 d6    	vpcmpeqb k2,zmm4,zmm6
   7dd38:	62 61 fd 08 6e f8    	vmovq  xmm31,rax
   7dd3e:	c4 e1 fb 93 c2       	kmovq  rax,k2
   7dd43:	62 f1 65 48 74 d6    	vpcmpeqb k2,zmm3,zmm6
   7dd49:	c4 e1 f9 6e f0       	vmovq  xmm6,rax
   7dd4e:	c4 e1 fb 93 c3       	kmovq  rax,k3
   7dd53:	62 d1 65 48 74 d8    	vpcmpeqb k3,zmm3,zmm8
   7dd59:	c4 61 f9 6e c0       	vmovq  xmm8,rax
   7dd5e:	c4 e1 fb 93 c1       	kmovq  rax,k1
   7dd63:	62 b1 65 48 74 ca    	vpcmpeqb k1,zmm3,zmm18
   7dd69:	62 e1 fd 08 6e d1    	vmovq  xmm18,rcx
   7dd6f:	c4 e1 fb 93 c9       	kmovq  rcx,k1
   7dd74:	62 d1 65 48 74 cb    	vpcmpeqb k1,zmm3,zmm11
   7dd7a:	c4 61 f9 6e d9       	vmovq  xmm11,rcx
   7dd7f:	c4 e1 fb 93 c9       	kmovq  rcx,k1
   7dd84:	62 f1 65 48 74 cf    	vpcmpeqb k1,zmm3,zmm7
   7dd8a:	c4 e1 f9 6e f9       	vmovq  xmm7,rcx
   7dd8f:	c4 e1 fb 93 c9       	kmovq  rcx,k1
   7dd94:	62 f1 65 48 74 cd    	vpcmpeqb k1,zmm3,zmm5
   7dd9a:	c4 e1 f9 6e e9       	vmovq  xmm5,rcx
   7dd9f:	c4 e1 fb 93 c9       	kmovq  rcx,k1
   7dda4:	c4 41 19 6c c9       	vpunpcklqdq xmm9,xmm12,xmm9
   7dda9:	c4 61 f9 6e e1       	vmovq  xmm12,rcx
   7ddae:	c4 e1 fb 93 cb       	kmovq  rcx,k3
   7ddb3:	c4 41 01 6c ed       	vpunpcklqdq xmm13,xmm15,xmm13
   7ddb8:	c4 61 f9 6e f9       	vmovq  xmm15,rcx
   7ddbd:	c4 e1 fb 93 ca       	kmovq  rcx,k2
   7ddc2:	c4 43 15 38 c9 01    	vinserti128 ymm9,ymm13,xmm9,0x1
   7ddc8:	62 51 fd 00 6c ee    	vpunpcklqdq xmm13,xmm16,xmm14
   7ddce:	62 31 e5 00 6c f1    	vpunpcklqdq xmm14,xmm19,xmm17
   7ddd4:	c4 43 0d 38 ed 01    	vinserti128 ymm13,ymm14,xmm13,0x1
   7ddda:	62 53 95 48 3a c9 01 	vinserti64x4 zmm9,zmm13,ymm9,0x1
   7dde1:	62 71 b5 48 db e8    	vpandq zmm13,zmm9,zmm0
   7dde7:	62 72 7d 48 5a 35 df 	vbroadcasti32x4 zmm14,XMMWORD PTR [rip+0xfffffffffff919df]        # f7d0 <GCC_except_table146+0x120>
   7ddee:	19 f9 ff 
   7ddf1:	62 52 0d 48 00 ed    	vpshufb zmm13,zmm14,zmm13
   7ddf7:	62 d1 35 48 71 d1 04 	vpsrlw zmm9,zmm9,0x4
   7ddfe:	62 71 b5 48 db c8    	vpandq zmm9,zmm9,zmm0
   7de04:	62 52 0d 48 00 c9    	vpshufb zmm9,zmm14,zmm9
   7de0a:	62 51 35 48 fc cd    	vpaddb zmm9,zmm9,zmm13
   7de10:	62 31 d5 00 6c ec    	vpunpcklqdq xmm13,xmm21,xmm20
   7de16:	62 a1 c5 00 6c c6    	vpunpcklqdq xmm16,xmm23,xmm22
   7de1c:	62 53 7d 20 38 ed 01 	vinserti32x4 ymm13,ymm16,xmm13,0x1
   7de23:	62 81 b5 00 6c c0    	vpunpcklqdq xmm16,xmm25,xmm24
   7de29:	62 11 ad 08 6c d2    	vpunpcklqdq xmm10,xmm10,xmm26
   7de2f:	62 33 2d 28 38 d0 01 	vinserti32x4 ymm10,ymm10,xmm16,0x1
   7de36:	62 53 ad 48 3a d5 01 	vinserti64x4 zmm10,zmm10,ymm13,0x1
   7de3d:	62 71 ad 48 db e8    	vpandq zmm13,zmm10,zmm0
   7de43:	62 52 0d 48 00 ed    	vpshufb zmm13,zmm14,zmm13
   7de49:	62 d1 2d 48 71 d2 04 	vpsrlw zmm10,zmm10,0x4
   7de50:	62 71 ad 48 db d0    	vpandq zmm10,zmm10,zmm0
   7de56:	62 52 0d 48 00 d2    	vpshufb zmm10,zmm14,zmm10
   7de5c:	62 51 2d 48 fc d5    	vpaddb zmm10,zmm10,zmm13
   7de62:	62 51 2d 48 fc c9    	vpaddb zmm9,zmm10,zmm9
   7de68:	62 11 9d 00 6c d3    	vpunpcklqdq xmm10,xmm28,xmm27
   7de6e:	62 11 8d 00 6c ed    	vpunpcklqdq xmm13,xmm30,xmm29
   7de74:	c4 43 15 38 d2 01    	vinserti128 ymm10,ymm13,xmm10,0x1
   7de7a:	62 91 cd 08 6c f7    	vpunpcklqdq xmm6,xmm6,xmm31
   7de80:	62 51 ed 00 6c c0    	vpunpcklqdq xmm8,xmm18,xmm8
   7de86:	c4 e3 3d 38 f6 01    	vinserti128 ymm6,ymm8,xmm6,0x1
   7de8c:	62 d3 cd 48 3a f2 01 	vinserti64x4 zmm6,zmm6,ymm10,0x1
   7de93:	62 71 cd 48 db c0    	vpandq zmm8,zmm6,zmm0
   7de99:	62 52 0d 48 00 c0    	vpshufb zmm8,zmm14,zmm8
   7de9f:	62 f1 4d 48 71 d6 04 	vpsrlw zmm6,zmm6,0x4
   7dea6:	62 f1 cd 48 db f0    	vpandq zmm6,zmm6,zmm0
   7deac:	62 f2 0d 48 00 f6    	vpshufb zmm6,zmm14,zmm6
   7deb2:	62 d1 4d 48 fc f0    	vpaddb zmm6,zmm6,zmm8
   7deb8:	62 d1 4d 48 fc f1    	vpaddb zmm6,zmm6,zmm9
   7debe:	c4 c1 41 6c fb       	vpunpcklqdq xmm7,xmm7,xmm11
   7dec3:	c4 61 f9 6e c1       	vmovq  xmm8,rcx
   7dec8:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7decd:	c5 99 6c ed          	vpunpcklqdq xmm5,xmm12,xmm5
   7ded1:	c4 41 31 ef c9       	vpxor  xmm9,xmm9,xmm9
   7ded6:	c4 e3 55 38 ef 01    	vinserti128 ymm5,ymm5,xmm7,0x1
   7dedc:	c4 c1 39 6c ff       	vpunpcklqdq xmm7,xmm8,xmm15
   7dee1:	c4 61 f9 6e c1       	vmovq  xmm8,rcx
   7dee6:	c4 61 f9 6e d0       	vmovq  xmm10,rax
   7deeb:	c4 41 29 6c c0       	vpunpcklqdq xmm8,xmm10,xmm8
   7def0:	c4 e3 3d 38 ff 01    	vinserti128 ymm7,ymm8,xmm7,0x1
   7def6:	62 f3 c5 48 3a ed 01 	vinserti64x4 zmm5,zmm7,ymm5,0x1
   7defd:	62 f1 d5 48 db f8    	vpandq zmm7,zmm5,zmm0
   7df03:	62 f2 0d 48 00 ff    	vpshufb zmm7,zmm14,zmm7
   7df09:	62 f1 55 48 71 d5 04 	vpsrlw zmm5,zmm5,0x4
   7df10:	62 f1 d5 48 db e8    	vpandq zmm5,zmm5,zmm0
   7df16:	62 f2 0d 48 00 ed    	vpshufb zmm5,zmm14,zmm5
   7df1c:	62 f1 55 48 fc ef    	vpaddb zmm5,zmm5,zmm7
   7df22:	62 f1 55 48 fc ee    	vpaddb zmm5,zmm5,zmm6
   7df28:	62 d1 55 48 f6 e9    	vpsadbw zmm5,zmm5,zmm9
   7df2e:	62 f1 fe 48 7f 2a    	vmovdqu64 ZMMWORD PTR [rdx],zmm5
   7df34:	62 f2 7d 48 58 2d aa 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff947aa]        # 126e8 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x59a>
   7df3b:	47 f9 ff 
   7df3e:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7df44:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7df49:	f3 48 0f b8 c0       	popcnt rax,rax
   7df4e:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7df54:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7df59:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7df5f:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7df64:	48 01 c1             	add    rcx,rax
   7df67:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7df6c:	f3 48 0f b8 c0       	popcnt rax,rax
   7df71:	48 01 c1             	add    rcx,rax
   7df74:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7df7a:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7df7f:	f3 48 0f b8 c0       	popcnt rax,rax
   7df84:	48 01 c8             	add    rax,rcx
   7df87:	48 89 42 40          	mov    QWORD PTR [rdx+0x40],rax
   7df8b:	62 f2 7d 48 58 2d 4b 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff9474b]        # 126e0 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x592>
   7df92:	47 f9 ff 
   7df95:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7df9b:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7dfa0:	f3 48 0f b8 c0       	popcnt rax,rax
   7dfa5:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7dfab:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7dfb0:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7dfb6:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7dfbb:	48 01 c1             	add    rcx,rax
   7dfbe:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7dfc3:	f3 48 0f b8 c0       	popcnt rax,rax
   7dfc8:	48 01 c1             	add    rcx,rax
   7dfcb:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7dfd1:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7dfd6:	f3 48 0f b8 c0       	popcnt rax,rax
   7dfdb:	48 01 c8             	add    rax,rcx
   7dfde:	62 f2 7d 48 58 2d a0 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff947a0]        # 12788 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x63a>
   7dfe5:	47 f9 ff 
   7dfe8:	48 89 42 48          	mov    QWORD PTR [rdx+0x48],rax
   7dfec:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7dff2:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7dff7:	f3 48 0f b8 c0       	popcnt rax,rax
   7dffc:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7e002:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7e007:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7e00d:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7e012:	48 01 c1             	add    rcx,rax
   7e015:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e01a:	f3 48 0f b8 c0       	popcnt rax,rax
   7e01f:	48 01 c1             	add    rcx,rax
   7e022:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7e028:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e02d:	f3 48 0f b8 c0       	popcnt rax,rax
   7e032:	48 01 c8             	add    rax,rcx
   7e035:	48 89 42 50          	mov    QWORD PTR [rdx+0x50],rax
   7e039:	62 f2 7d 48 58 2d 91 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff94691]        # 126d4 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x586>
   7e040:	46 f9 ff 
   7e043:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7e049:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e04e:	f3 48 0f b8 c0       	popcnt rax,rax
   7e053:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7e059:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7e05e:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7e064:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7e069:	48 01 c1             	add    rcx,rax
   7e06c:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e071:	f3 48 0f b8 c0       	popcnt rax,rax
   7e076:	48 01 c1             	add    rcx,rax
   7e079:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7e07f:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e084:	f3 48 0f b8 c0       	popcnt rax,rax
   7e089:	48 01 c8             	add    rax,rcx
   7e08c:	48 89 42 58          	mov    QWORD PTR [rdx+0x58],rax
   7e090:	c5 c9 ef f6          	vpxor  xmm6,xmm6,xmm6
   7e094:	c5 fe 7f 72 60       	vmovdqu YMMWORD PTR [rdx+0x60],ymm6
   7e099:	62 f1 6d 48 de f4    	vpmaxub zmm6,zmm2,zmm4
   7e09f:	62 f1 4d 48 de f1    	vpmaxub zmm6,zmm6,zmm1
   7e0a5:	62 f1 4d 48 de f3    	vpmaxub zmm6,zmm6,zmm3
   7e0ab:	62 f1 4d 48 64 c5    	vpcmpgtb k0,zmm6,zmm5
   7e0b1:	c4 e1 f8 98 c0       	kortestq k0,k0
   7e0b6:	0f 84 52 01 00 00    	je     7e20e <pivco::simd::x86_512::decode_canonical_nibbles_avx512+0x73e>
   7e0bc:	62 f2 7d 48 58 2d 3e 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff9463e]        # 12704 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x5b6>
   7e0c3:	46 f9 ff 
   7e0c6:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7e0cc:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e0d1:	f3 48 0f b8 c0       	popcnt rax,rax
   7e0d6:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7e0dc:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7e0e1:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7e0e6:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7e0ec:	c4 e1 fb 93 f0       	kmovq  rsi,k0
   7e0f1:	f3 48 0f b8 f6       	popcnt rsi,rsi
   7e0f6:	48 01 c6             	add    rsi,rax
   7e0f9:	48 01 ce             	add    rsi,rcx
   7e0fc:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7e102:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e107:	f3 48 0f b8 c0       	popcnt rax,rax
   7e10c:	48 01 f0             	add    rax,rsi
   7e10f:	48 89 42 60          	mov    QWORD PTR [rdx+0x60],rax
   7e113:	62 f2 7d 48 58 2d 9f 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff9469f]        # 127bc <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x66e>
   7e11a:	46 f9 ff 
   7e11d:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7e123:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e128:	f3 48 0f b8 c0       	popcnt rax,rax
   7e12d:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7e133:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7e138:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7e13d:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7e143:	c4 e1 fb 93 f0       	kmovq  rsi,k0
   7e148:	f3 48 0f b8 f6       	popcnt rsi,rsi
   7e14d:	48 01 c6             	add    rsi,rax
   7e150:	48 01 ce             	add    rsi,rcx
   7e153:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7e159:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e15e:	f3 48 0f b8 c0       	popcnt rax,rax
   7e163:	48 01 f0             	add    rax,rsi
   7e166:	48 89 42 68          	mov    QWORD PTR [rdx+0x68],rax
   7e16a:	62 f2 7d 48 58 2d e0 	vpbroadcastd zmm5,DWORD PTR [rip+0xfffffffffff945e0]        # 12754 <anon.124776aca20fdacfad895b31cf141ab1.29.llvm.9596310163039024024+0x606>
   7e171:	45 f9 ff 
   7e174:	62 f1 6d 48 74 c5    	vpcmpeqb k0,zmm2,zmm5
   7e17a:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e17f:	f3 48 0f b8 c0       	popcnt rax,rax
   7e184:	62 f1 75 48 74 c5    	vpcmpeqb k0,zmm1,zmm5
   7e18a:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7e18f:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7e194:	62 f1 5d 48 74 c5    	vpcmpeqb k0,zmm4,zmm5
   7e19a:	c4 e1 fb 93 f0       	kmovq  rsi,k0
   7e19f:	f3 48 0f b8 f6       	popcnt rsi,rsi
   7e1a4:	48 01 c6             	add    rsi,rax
   7e1a7:	48 01 ce             	add    rsi,rcx
   7e1aa:	62 f1 65 48 74 c5    	vpcmpeqb k0,zmm3,zmm5
   7e1b0:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e1b5:	f3 48 0f b8 c0       	popcnt rax,rax
   7e1ba:	48 01 f0             	add    rax,rsi
   7e1bd:	48 89 42 70          	mov    QWORD PTR [rdx+0x70],rax
   7e1c1:	62 f1 6d 48 74 c0    	vpcmpeqb k0,zmm2,zmm0
   7e1c7:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e1cc:	f3 48 0f b8 c0       	popcnt rax,rax
   7e1d1:	62 f1 75 48 74 c0    	vpcmpeqb k0,zmm1,zmm0
   7e1d7:	c4 e1 fb 93 c8       	kmovq  rcx,k0
   7e1dc:	f3 48 0f b8 c9       	popcnt rcx,rcx
   7e1e1:	62 f1 5d 48 74 c0    	vpcmpeqb k0,zmm4,zmm0
   7e1e7:	c4 e1 fb 93 f0       	kmovq  rsi,k0
   7e1ec:	f3 48 0f b8 f6       	popcnt rsi,rsi
   7e1f1:	48 01 c6             	add    rsi,rax
   7e1f4:	48 01 ce             	add    rsi,rcx
   7e1f7:	62 f1 65 48 74 c0    	vpcmpeqb k0,zmm3,zmm0
   7e1fd:	c4 e1 fb 93 c0       	kmovq  rax,k0
   7e202:	f3 48 0f b8 c0       	popcnt rax,rax
   7e207:	48 01 f0             	add    rax,rsi
   7e20a:	48 89 42 78          	mov    QWORD PTR [rdx+0x78],rax
   7e20e:	5d                   	pop    rbp
   7e20f:	c5 f8 77             	vzeroupper
   7e212:	c3                   	ret
   7e213:	cc                   	int3
   7e214:	cc                   	int3
   7e215:	cc                   	int3
   7e216:	cc                   	int3
   7e217:	cc                   	int3
   7e218:	cc                   	int3
   7e219:	cc                   	int3
   7e21a:	cc                   	int3
   7e21b:	cc                   	int3
   7e21c:	cc                   	int3
   7e21d:	cc                   	int3
   7e21e:	cc                   	int3
   7e21f:	cc                   	int3

