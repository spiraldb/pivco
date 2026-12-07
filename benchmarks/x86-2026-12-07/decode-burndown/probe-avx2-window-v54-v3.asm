
target/x86-prs/bin/probe-avx2-window-v54-v3:     file format elf64-x86-64


Disassembly of section .text:

00000000000505e0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2>:
   505e0:	55                   	push   rbp
   505e1:	48 89 e5             	mov    rbp,rsp
   505e4:	41 57                	push   r15
   505e6:	41 56                	push   r14
   505e8:	41 55                	push   r13
   505ea:	41 54                	push   r12
   505ec:	53                   	push   rbx
   505ed:	48 83 e4 e0          	and    rsp,0xffffffffffffffe0
   505f1:	48 81 ec a0 00 00 00 	sub    rsp,0xa0
   505f8:	4c 89 4c 24 20       	mov    QWORD PTR [rsp+0x20],r9
   505fd:	4c 89 44 24 18       	mov    QWORD PTR [rsp+0x18],r8
   50602:	49 89 c9             	mov    r9,rcx
   50605:	48 89 74 24 30       	mov    QWORD PTR [rsp+0x30],rsi
   5060a:	48 81 fa 00 04 00 00 	cmp    rdx,0x400
   50611:	48 89 54 24 28       	mov    QWORD PTR [rsp+0x28],rdx
   50616:	0f 83 9a 06 00 00    	jae    50cb6 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6d6>
   5061c:	31 f6                	xor    esi,esi
   5061e:	45 31 d2             	xor    r10d,r10d
   50621:	45 31 f6             	xor    r14d,r14d
   50624:	48 8d 86 00 01 00 00 	lea    rax,[rsi+0x100]
   5062b:	48 39 d0             	cmp    rax,rdx
   5062e:	0f 87 94 05 00 00    	ja     50bc8 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5e8>
   50634:	49 8d 86 00 01 00 00 	lea    rax,[r14+0x100]
   5063b:	48 3b 44 24 18       	cmp    rax,QWORD PTR [rsp+0x18]
   50640:	0f 87 82 05 00 00    	ja     50bc8 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5e8>
   50646:	49 8d 82 00 01 00 00 	lea    rax,[r10+0x100]
   5064d:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50651:	0f 87 71 05 00 00    	ja     50bc8 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5e8>
   50657:	4c 8d 3d 22 c3 fc ff 	lea    r15,[rip+0xfffffffffffcc322]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   5065e:	4c 8d 05 1b d3 fc ff 	lea    r8,[rip+0xfffffffffffcd31b]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50665:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   50669:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   5066d:	4c 8b 64 24 20       	mov    r12,QWORD PTR [rsp+0x20]
   50672:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   50679:	1f 84 00 00 00 00 00 
   50680:	49 89 f5             	mov    r13,rsi
   50683:	49 c1 ed 03          	shr    r13,0x3
   50687:	42 8b 04 2f          	mov    eax,DWORD PTR [rdi+r13*1]
   5068b:	42 8b 5c 2f 04       	mov    ebx,DWORD PTR [rdi+r13*1+0x4]
   50690:	0f b7 c8             	movzx  ecx,ax
   50693:	31 d2                	xor    edx,edx
   50695:	f3 0f b8 d1          	popcnt edx,ecx
   50699:	45 31 db             	xor    r11d,r11d
   5069c:	f3 44 0f b8 d8       	popcnt r11d,eax
   506a1:	0f b6 c8             	movzx  ecx,al
   506a4:	c1 e1 04             	shl    ecx,0x4
   506a7:	c4 a1 79 6f 14 39    	vmovdqa xmm2,XMMWORD PTR [rcx+r15*1]
   506ad:	89 c1                	mov    ecx,eax
   506af:	c1 e9 0c             	shr    ecx,0xc
   506b2:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   506b8:	c4 a3 6d 38 14 39 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [rcx+r15*1],0x1
   506bf:	0f b6 cc             	movzx  ecx,ah
   506c2:	c1 e8 18             	shr    eax,0x18
   506c5:	c4 c2 79 59 1c c0    	vpbroadcastq xmm3,QWORD PTR [r8+rax*8]
   506cb:	c4 c2 79 59 24 c8    	vpbroadcastq xmm4,QWORD PTR [r8+rcx*8]
   506d1:	c4 e3 5d 38 db 01    	vinserti128 ymm3,ymm4,xmm3,0x1
   506d7:	c4 e3 7d 02 db cc    	vpblendd ymm3,ymm0,ymm3,0xcc
   506dd:	c5 e5 fc d2          	vpaddb ymm2,ymm3,ymm2
   506e1:	4c 89 f0             	mov    rax,r14
   506e4:	48 29 d0             	sub    rax,rdx
   506e7:	c4 81 7a 6f 1c 31    	vmovdqu xmm3,XMMWORD PTR [r9+r14*1]
   506ed:	c4 a3 65 38 5c 08 10 	vinserti128 ymm3,ymm3,XMMWORD PTR [rax+r9*1+0x10],0x1
   506f4:	01 
   506f5:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   506f9:	c4 81 7a 6f 24 14    	vmovdqu xmm4,XMMWORD PTR [r12+r10*1]
   506ff:	c4 e3 5d 38 24 02 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rdx+rax*1],0x1
   50706:	c4 e2 5d 00 e2       	vpshufb ymm4,ymm4,ymm2
   5070b:	c5 ed ef d1          	vpxor  ymm2,ymm2,ymm1
   5070f:	c4 e2 65 00 d2       	vpshufb ymm2,ymm3,ymm2
   50714:	c5 ed eb d4          	vpor   ymm2,ymm2,ymm4
   50718:	4d 29 de             	sub    r14,r11
   5071b:	4d 01 da             	add    r10,r11
   5071e:	0f b7 c3             	movzx  eax,bx
   50721:	31 d2                	xor    edx,edx
   50723:	f3 0f b8 d0          	popcnt edx,eax
   50727:	45 31 db             	xor    r11d,r11d
   5072a:	f3 44 0f b8 db       	popcnt r11d,ebx
   5072f:	0f b6 c3             	movzx  eax,bl
   50732:	c1 e0 04             	shl    eax,0x4
   50735:	c4 a1 79 6f 1c 38    	vmovdqa xmm3,XMMWORD PTR [rax+r15*1]
   5073b:	89 d8                	mov    eax,ebx
   5073d:	c1 e8 0c             	shr    eax,0xc
   50740:	25 f0 0f 00 00       	and    eax,0xff0
   50745:	c4 a3 65 38 1c 38 01 	vinserti128 ymm3,ymm3,XMMWORD PTR [rax+r15*1],0x1
   5074c:	0f b6 c7             	movzx  eax,bh
   5074f:	c1 eb 18             	shr    ebx,0x18
   50752:	c4 c2 79 59 24 d8    	vpbroadcastq xmm4,QWORD PTR [r8+rbx*8]
   50758:	c4 c2 79 59 2c c0    	vpbroadcastq xmm5,QWORD PTR [r8+rax*8]
   5075e:	c4 e3 55 38 e4 01    	vinserti128 ymm4,ymm5,xmm4,0x1
   50764:	c4 e3 7d 02 e4 cc    	vpblendd ymm4,ymm0,ymm4,0xcc
   5076a:	c5 dd fc db          	vpaddb ymm3,ymm4,ymm3
   5076e:	4c 89 f0             	mov    rax,r14
   50771:	48 29 d0             	sub    rax,rdx
   50774:	c4 81 7a 6f 64 31 20 	vmovdqu xmm4,XMMWORD PTR [r9+r14*1+0x20]
   5077b:	c4 a3 5d 38 64 08 30 	vinserti128 ymm4,ymm4,XMMWORD PTR [rax+r9*1+0x30],0x1
   50782:	01 
   50783:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   50787:	c4 81 7a 6f 2c 14    	vmovdqu xmm5,XMMWORD PTR [r12+r10*1]
   5078d:	c4 e3 55 38 2c 02 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [rdx+rax*1],0x1
   50794:	c4 e2 55 00 eb       	vpshufb ymm5,ymm5,ymm3
   50799:	c5 e5 ef d9          	vpxor  ymm3,ymm3,ymm1
   5079d:	c4 e2 5d 00 db       	vpshufb ymm3,ymm4,ymm3
   507a2:	c5 e5 eb dd          	vpor   ymm3,ymm3,ymm5
   507a6:	4d 29 de             	sub    r14,r11
   507a9:	4d 01 da             	add    r10,r11
   507ac:	42 8b 44 2f 08       	mov    eax,DWORD PTR [rdi+r13*1+0x8]
   507b1:	0f b7 c8             	movzx  ecx,ax
   507b4:	31 d2                	xor    edx,edx
   507b6:	f3 0f b8 d1          	popcnt edx,ecx
   507ba:	45 31 db             	xor    r11d,r11d
   507bd:	f3 44 0f b8 d8       	popcnt r11d,eax
   507c2:	0f b6 c8             	movzx  ecx,al
   507c5:	c1 e1 04             	shl    ecx,0x4
   507c8:	c4 a1 79 6f 24 39    	vmovdqa xmm4,XMMWORD PTR [rcx+r15*1]
   507ce:	89 c1                	mov    ecx,eax
   507d0:	c1 e9 0c             	shr    ecx,0xc
   507d3:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   507d9:	c4 a3 5d 38 24 39 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rcx+r15*1],0x1
   507e0:	0f b6 cc             	movzx  ecx,ah
   507e3:	c1 e8 18             	shr    eax,0x18
   507e6:	c4 c2 79 59 2c c0    	vpbroadcastq xmm5,QWORD PTR [r8+rax*8]
   507ec:	c4 c2 79 59 34 c8    	vpbroadcastq xmm6,QWORD PTR [r8+rcx*8]
   507f2:	c4 e3 4d 38 ed 01    	vinserti128 ymm5,ymm6,xmm5,0x1
   507f8:	c4 e3 7d 02 ed cc    	vpblendd ymm5,ymm0,ymm5,0xcc
   507fe:	c5 d5 fc e4          	vpaddb ymm4,ymm5,ymm4
   50802:	4c 89 f0             	mov    rax,r14
   50805:	48 29 d0             	sub    rax,rdx
   50808:	c4 81 7a 6f 6c 31 40 	vmovdqu xmm5,XMMWORD PTR [r9+r14*1+0x40]
   5080f:	c4 a3 55 38 6c 08 50 	vinserti128 ymm5,ymm5,XMMWORD PTR [rax+r9*1+0x50],0x1
   50816:	01 
   50817:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   5081b:	c4 81 7a 6f 34 14    	vmovdqu xmm6,XMMWORD PTR [r12+r10*1]
   50821:	c4 e3 4d 38 34 02 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [rdx+rax*1],0x1
   50828:	c4 e2 4d 00 f4       	vpshufb ymm6,ymm6,ymm4
   5082d:	c5 dd ef e1          	vpxor  ymm4,ymm4,ymm1
   50831:	c4 e2 55 00 e4       	vpshufb ymm4,ymm5,ymm4
   50836:	c5 dd eb e6          	vpor   ymm4,ymm4,ymm6
   5083a:	4d 29 de             	sub    r14,r11
   5083d:	4d 01 da             	add    r10,r11
   50840:	42 8b 44 2f 0c       	mov    eax,DWORD PTR [rdi+r13*1+0xc]
   50845:	0f b7 c8             	movzx  ecx,ax
   50848:	31 d2                	xor    edx,edx
   5084a:	f3 0f b8 d1          	popcnt edx,ecx
   5084e:	45 31 db             	xor    r11d,r11d
   50851:	f3 44 0f b8 d8       	popcnt r11d,eax
   50856:	0f b6 c8             	movzx  ecx,al
   50859:	c1 e1 04             	shl    ecx,0x4
   5085c:	c4 a1 79 6f 2c 39    	vmovdqa xmm5,XMMWORD PTR [rcx+r15*1]
   50862:	89 c1                	mov    ecx,eax
   50864:	c1 e9 0c             	shr    ecx,0xc
   50867:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   5086d:	c4 a3 55 38 2c 39 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [rcx+r15*1],0x1
   50874:	0f b6 cc             	movzx  ecx,ah
   50877:	c1 e8 18             	shr    eax,0x18
   5087a:	c4 c2 79 59 34 c0    	vpbroadcastq xmm6,QWORD PTR [r8+rax*8]
   50880:	c4 c2 79 59 3c c8    	vpbroadcastq xmm7,QWORD PTR [r8+rcx*8]
   50886:	c4 e3 45 38 f6 01    	vinserti128 ymm6,ymm7,xmm6,0x1
   5088c:	c4 e3 7d 02 f6 cc    	vpblendd ymm6,ymm0,ymm6,0xcc
   50892:	c5 cd fc ed          	vpaddb ymm5,ymm6,ymm5
   50896:	4c 89 f0             	mov    rax,r14
   50899:	48 29 d0             	sub    rax,rdx
   5089c:	c4 81 7a 6f 74 31 60 	vmovdqu xmm6,XMMWORD PTR [r9+r14*1+0x60]
   508a3:	c4 a3 4d 38 74 08 70 	vinserti128 ymm6,ymm6,XMMWORD PTR [rax+r9*1+0x70],0x1
   508aa:	01 
   508ab:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   508af:	c4 81 7a 6f 3c 14    	vmovdqu xmm7,XMMWORD PTR [r12+r10*1]
   508b5:	c4 e3 45 38 3c 02 01 	vinserti128 ymm7,ymm7,XMMWORD PTR [rdx+rax*1],0x1
   508bc:	c4 e2 45 00 fd       	vpshufb ymm7,ymm7,ymm5
   508c1:	c5 d5 ef e9          	vpxor  ymm5,ymm5,ymm1
   508c5:	c4 e2 4d 00 ed       	vpshufb ymm5,ymm6,ymm5
   508ca:	c5 d5 eb ef          	vpor   ymm5,ymm5,ymm7
   508ce:	4d 29 de             	sub    r14,r11
   508d1:	4d 01 da             	add    r10,r11
   508d4:	42 8b 44 2f 10       	mov    eax,DWORD PTR [rdi+r13*1+0x10]
   508d9:	0f b7 c8             	movzx  ecx,ax
   508dc:	31 d2                	xor    edx,edx
   508de:	f3 0f b8 d1          	popcnt edx,ecx
   508e2:	45 31 db             	xor    r11d,r11d
   508e5:	f3 44 0f b8 d8       	popcnt r11d,eax
   508ea:	0f b6 c8             	movzx  ecx,al
   508ed:	c1 e1 04             	shl    ecx,0x4
   508f0:	c4 a1 79 6f 34 39    	vmovdqa xmm6,XMMWORD PTR [rcx+r15*1]
   508f6:	89 c1                	mov    ecx,eax
   508f8:	c1 e9 0c             	shr    ecx,0xc
   508fb:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   50901:	c4 a3 4d 38 34 39 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [rcx+r15*1],0x1
   50908:	0f b6 cc             	movzx  ecx,ah
   5090b:	c1 e8 18             	shr    eax,0x18
   5090e:	c4 c2 79 59 3c c0    	vpbroadcastq xmm7,QWORD PTR [r8+rax*8]
   50914:	c4 42 79 59 04 c8    	vpbroadcastq xmm8,QWORD PTR [r8+rcx*8]
   5091a:	c4 e3 3d 38 ff 01    	vinserti128 ymm7,ymm8,xmm7,0x1
   50920:	c4 e3 7d 02 ff cc    	vpblendd ymm7,ymm0,ymm7,0xcc
   50926:	c5 c5 fc f6          	vpaddb ymm6,ymm7,ymm6
   5092a:	4c 89 f0             	mov    rax,r14
   5092d:	48 29 d0             	sub    rax,rdx
   50930:	c4 81 7a 6f bc 31 80 	vmovdqu xmm7,XMMWORD PTR [r9+r14*1+0x80]
   50937:	00 00 00 
   5093a:	c4 a3 45 38 bc 08 90 	vinserti128 ymm7,ymm7,XMMWORD PTR [rax+r9*1+0x90],0x1
   50941:	00 00 00 01 
   50945:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   50949:	c4 01 7a 6f 04 14    	vmovdqu xmm8,XMMWORD PTR [r12+r10*1]
   5094f:	c4 63 3d 38 04 02 01 	vinserti128 ymm8,ymm8,XMMWORD PTR [rdx+rax*1],0x1
   50956:	c4 62 3d 00 c6       	vpshufb ymm8,ymm8,ymm6
   5095b:	c5 cd ef f1          	vpxor  ymm6,ymm6,ymm1
   5095f:	c4 e2 45 00 f6       	vpshufb ymm6,ymm7,ymm6
   50964:	c5 bd eb f6          	vpor   ymm6,ymm8,ymm6
   50968:	4d 29 de             	sub    r14,r11
   5096b:	4d 01 da             	add    r10,r11
   5096e:	42 8b 44 2f 14       	mov    eax,DWORD PTR [rdi+r13*1+0x14]
   50973:	0f b7 c8             	movzx  ecx,ax
   50976:	31 d2                	xor    edx,edx
   50978:	f3 0f b8 d1          	popcnt edx,ecx
   5097c:	45 31 db             	xor    r11d,r11d
   5097f:	f3 44 0f b8 d8       	popcnt r11d,eax
   50984:	0f b6 c8             	movzx  ecx,al
   50987:	c1 e1 04             	shl    ecx,0x4
   5098a:	c4 a1 79 6f 3c 39    	vmovdqa xmm7,XMMWORD PTR [rcx+r15*1]
   50990:	89 c1                	mov    ecx,eax
   50992:	c1 e9 0c             	shr    ecx,0xc
   50995:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   5099b:	c4 a3 45 38 3c 39 01 	vinserti128 ymm7,ymm7,XMMWORD PTR [rcx+r15*1],0x1
   509a2:	0f b6 cc             	movzx  ecx,ah
   509a5:	c1 e8 18             	shr    eax,0x18
   509a8:	c4 42 79 59 04 c0    	vpbroadcastq xmm8,QWORD PTR [r8+rax*8]
   509ae:	c4 42 79 59 0c c8    	vpbroadcastq xmm9,QWORD PTR [r8+rcx*8]
   509b4:	c4 43 35 38 c0 01    	vinserti128 ymm8,ymm9,xmm8,0x1
   509ba:	c4 43 7d 02 c0 cc    	vpblendd ymm8,ymm0,ymm8,0xcc
   509c0:	c5 bd fc ff          	vpaddb ymm7,ymm8,ymm7
   509c4:	4c 89 f0             	mov    rax,r14
   509c7:	48 29 d0             	sub    rax,rdx
   509ca:	c4 01 7a 6f 84 31 a0 	vmovdqu xmm8,XMMWORD PTR [r9+r14*1+0xa0]
   509d1:	00 00 00 
   509d4:	c4 23 3d 38 84 08 b0 	vinserti128 ymm8,ymm8,XMMWORD PTR [rax+r9*1+0xb0],0x1
   509db:	00 00 00 01 
   509df:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   509e3:	c4 01 7a 6f 0c 14    	vmovdqu xmm9,XMMWORD PTR [r12+r10*1]
   509e9:	c4 63 35 38 0c 02 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [rdx+rax*1],0x1
   509f0:	c4 62 35 00 cf       	vpshufb ymm9,ymm9,ymm7
   509f5:	c5 c5 ef f9          	vpxor  ymm7,ymm7,ymm1
   509f9:	c4 e2 3d 00 ff       	vpshufb ymm7,ymm8,ymm7
   509fe:	c5 b5 eb ff          	vpor   ymm7,ymm9,ymm7
   50a02:	4d 29 de             	sub    r14,r11
   50a05:	4d 01 da             	add    r10,r11
   50a08:	42 8b 44 2f 18       	mov    eax,DWORD PTR [rdi+r13*1+0x18]
   50a0d:	0f b7 c8             	movzx  ecx,ax
   50a10:	31 d2                	xor    edx,edx
   50a12:	f3 0f b8 d1          	popcnt edx,ecx
   50a16:	45 31 db             	xor    r11d,r11d
   50a19:	f3 44 0f b8 d8       	popcnt r11d,eax
   50a1e:	0f b6 c8             	movzx  ecx,al
   50a21:	c1 e1 04             	shl    ecx,0x4
   50a24:	c4 21 79 6f 04 39    	vmovdqa xmm8,XMMWORD PTR [rcx+r15*1]
   50a2a:	89 c1                	mov    ecx,eax
   50a2c:	c1 e9 0c             	shr    ecx,0xc
   50a2f:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   50a35:	c4 23 3d 38 04 39 01 	vinserti128 ymm8,ymm8,XMMWORD PTR [rcx+r15*1],0x1
   50a3c:	0f b6 cc             	movzx  ecx,ah
   50a3f:	c1 e8 18             	shr    eax,0x18
   50a42:	c4 42 79 59 0c c0    	vpbroadcastq xmm9,QWORD PTR [r8+rax*8]
   50a48:	c4 42 79 59 14 c8    	vpbroadcastq xmm10,QWORD PTR [r8+rcx*8]
   50a4e:	c4 43 2d 38 c9 01    	vinserti128 ymm9,ymm10,xmm9,0x1
   50a54:	c4 43 7d 02 c9 cc    	vpblendd ymm9,ymm0,ymm9,0xcc
   50a5a:	c4 41 35 fc c0       	vpaddb ymm8,ymm9,ymm8
   50a5f:	4c 89 f0             	mov    rax,r14
   50a62:	48 29 d0             	sub    rax,rdx
   50a65:	c4 01 7a 6f 8c 31 c0 	vmovdqu xmm9,XMMWORD PTR [r9+r14*1+0xc0]
   50a6c:	00 00 00 
   50a6f:	c4 23 35 38 8c 08 d0 	vinserti128 ymm9,ymm9,XMMWORD PTR [rax+r9*1+0xd0],0x1
   50a76:	00 00 00 01 
   50a7a:	4b 8d 04 14          	lea    rax,[r12+r10*1]
   50a7e:	c4 01 7a 6f 14 14    	vmovdqu xmm10,XMMWORD PTR [r12+r10*1]
   50a84:	c4 63 2d 38 14 02 01 	vinserti128 ymm10,ymm10,XMMWORD PTR [rdx+rax*1],0x1
   50a8b:	c4 42 2d 00 d0       	vpshufb ymm10,ymm10,ymm8
   50a90:	c5 3d ef c1          	vpxor  ymm8,ymm8,ymm1
   50a94:	c4 42 35 00 c0       	vpshufb ymm8,ymm9,ymm8
   50a99:	c4 41 3d eb c2       	vpor   ymm8,ymm8,ymm10
   50a9e:	4d 29 de             	sub    r14,r11
   50aa1:	4c 89 d3             	mov    rbx,r10
   50aa4:	4c 01 db             	add    rbx,r11
   50aa7:	42 8b 54 2f 1c       	mov    edx,DWORD PTR [rdi+r13*1+0x1c]
   50aac:	0f b7 c2             	movzx  eax,dx
   50aaf:	45 31 db             	xor    r11d,r11d
   50ab2:	f3 44 0f b8 d8       	popcnt r11d,eax
   50ab7:	31 c0                	xor    eax,eax
   50ab9:	f3 0f b8 c2          	popcnt eax,edx
   50abd:	44 0f b6 d2          	movzx  r10d,dl
   50ac1:	41 c1 e2 04          	shl    r10d,0x4
   50ac5:	c4 01 79 6f 0c 3a    	vmovdqa xmm9,XMMWORD PTR [r10+r15*1]
   50acb:	41 89 d2             	mov    r10d,edx
   50ace:	41 c1 ea 0c          	shr    r10d,0xc
   50ad2:	41 81 e2 f0 0f 00 00 	and    r10d,0xff0
   50ad9:	c4 03 35 38 0c 3a 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [r10+r15*1],0x1
   50ae0:	0f b6 ce             	movzx  ecx,dh
   50ae3:	c1 ea 18             	shr    edx,0x18
   50ae6:	c4 42 79 59 14 d0    	vpbroadcastq xmm10,QWORD PTR [r8+rdx*8]
   50aec:	c4 42 79 59 1c c8    	vpbroadcastq xmm11,QWORD PTR [r8+rcx*8]
   50af2:	c4 43 25 38 d2 01    	vinserti128 ymm10,ymm11,xmm10,0x1
   50af8:	c4 43 7d 02 d2 cc    	vpblendd ymm10,ymm0,ymm10,0xcc
   50afe:	c4 41 2d fc c9       	vpaddb ymm9,ymm10,ymm9
   50b03:	c4 01 7a 6f 94 31 e0 	vmovdqu xmm10,XMMWORD PTR [r9+r14*1+0xe0]
   50b0a:	00 00 00 
   50b0d:	4d 89 f5             	mov    r13,r14
   50b10:	4d 29 de             	sub    r14,r11
   50b13:	c4 03 2d 38 94 0e f0 	vinserti128 ymm10,ymm10,XMMWORD PTR [r14+r9*1+0xf0],0x1
   50b1a:	00 00 00 01 
   50b1e:	49 8d 0c 1c          	lea    rcx,[r12+rbx*1]
   50b22:	c4 41 7a 6f 1c 1c    	vmovdqu xmm11,XMMWORD PTR [r12+rbx*1]
   50b28:	c4 43 25 38 1c 0b 01 	vinserti128 ymm11,ymm11,XMMWORD PTR [r11+rcx*1],0x1
   50b2f:	48 8b 4d 18          	mov    rcx,QWORD PTR [rbp+0x18]
   50b33:	48 8b 54 24 28       	mov    rdx,QWORD PTR [rsp+0x28]
   50b38:	c4 42 25 00 d9       	vpshufb ymm11,ymm11,ymm9
   50b3d:	c5 35 ef c9          	vpxor  ymm9,ymm9,ymm1
   50b41:	c4 42 2d 00 c9       	vpshufb ymm9,ymm10,ymm9
   50b46:	c4 41 35 eb cb       	vpor   ymm9,ymm9,ymm11
   50b4b:	49 29 c5             	sub    r13,rax
   50b4e:	4d 8d b5 00 01 00 00 	lea    r14,[r13+0x100]
   50b55:	c5 fe 7f 14 31       	vmovdqu YMMWORD PTR [rcx+rsi*1],ymm2
   50b5a:	c5 fe 7f 5c 31 20    	vmovdqu YMMWORD PTR [rcx+rsi*1+0x20],ymm3
   50b60:	c5 fe 7f 64 31 40    	vmovdqu YMMWORD PTR [rcx+rsi*1+0x40],ymm4
   50b66:	c5 fe 7f 6c 31 60    	vmovdqu YMMWORD PTR [rcx+rsi*1+0x60],ymm5
   50b6c:	c5 fe 7f b4 31 80 00 	vmovdqu YMMWORD PTR [rcx+rsi*1+0x80],ymm6
   50b73:	00 00 
   50b75:	c5 fe 7f bc 31 a0 00 	vmovdqu YMMWORD PTR [rcx+rsi*1+0xa0],ymm7
   50b7c:	00 00 
   50b7e:	c5 7e 7f 84 31 c0 00 	vmovdqu YMMWORD PTR [rcx+rsi*1+0xc0],ymm8
   50b85:	00 00 
   50b87:	c5 7e 7f 8c 31 e0 00 	vmovdqu YMMWORD PTR [rcx+rsi*1+0xe0],ymm9
   50b8e:	00 00 
   50b90:	4c 8d 14 03          	lea    r10,[rbx+rax*1]
   50b94:	48 8d 8e 00 02 00 00 	lea    rcx,[rsi+0x200]
   50b9b:	48 81 c6 00 01 00 00 	add    rsi,0x100
   50ba2:	48 39 d1             	cmp    rcx,rdx
   50ba5:	77 21                	ja     50bc8 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5e8>
   50ba7:	49 81 c5 00 02 00 00 	add    r13,0x200
   50bae:	4c 3b 6c 24 18       	cmp    r13,QWORD PTR [rsp+0x18]
   50bb3:	77 13                	ja     50bc8 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5e8>
   50bb5:	48 01 d8             	add    rax,rbx
   50bb8:	48 05 00 01 00 00    	add    rax,0x100
   50bbe:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50bc2:	0f 86 b8 fa ff ff    	jbe    50680 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xa0>
   50bc8:	48 8d 46 20          	lea    rax,[rsi+0x20]
   50bcc:	48 39 d0             	cmp    rax,rdx
   50bcf:	0f 86 a4 06 00 00    	jbe    51279 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xc99>
   50bd5:	49 89 f5             	mov    r13,rsi
   50bd8:	4d 89 f7             	mov    r15,r14
   50bdb:	49 8d 45 10          	lea    rax,[r13+0x10]
   50bdf:	48 39 d0             	cmp    rax,rdx
   50be2:	0f 87 9e 07 00 00    	ja     51386 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xda6>
   50be8:	49 8d 47 10          	lea    rax,[r15+0x10]
   50bec:	48 3b 44 24 18       	cmp    rax,QWORD PTR [rsp+0x18]
   50bf1:	4c 8b 64 24 20       	mov    r12,QWORD PTR [rsp+0x20]
   50bf6:	4c 8b 5d 18          	mov    r11,QWORD PTR [rbp+0x18]
   50bfa:	0f 87 81 07 00 00    	ja     51381 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xda1>
   50c00:	49 8d 42 10          	lea    rax,[r10+0x10]
   50c04:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50c08:	0f 87 73 07 00 00    	ja     51381 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xda1>
   50c0e:	48 8d 1d 6b bd fc ff 	lea    rbx,[rip+0xfffffffffffcbd6b]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50c15:	4c 8d 35 64 cd fc ff 	lea    r14,[rip+0xfffffffffffccd64]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50c1c:	c5 f9 76 c0          	vpcmpeqd xmm0,xmm0,xmm0
   50c20:	4c 89 e8             	mov    rax,r13
   50c23:	48 c1 e8 03          	shr    rax,0x3
   50c27:	0f b7 04 07          	movzx  eax,WORD PTR [rdi+rax*1]
   50c2b:	0f b6 c8             	movzx  ecx,al
   50c2e:	c4 81 7a 6f 0c 39    	vmovdqu xmm1,XMMWORD PTR [r9+r15*1]
   50c34:	c4 81 7a 6f 14 14    	vmovdqu xmm2,XMMWORD PTR [r12+r10*1]
   50c3a:	c1 e1 04             	shl    ecx,0x4
   50c3d:	31 f6                	xor    esi,esi
   50c3f:	f3 0f b8 f0          	popcnt esi,eax
   50c43:	c1 e8 08             	shr    eax,0x8
   50c46:	c4 c1 7a 7e 1c c6    	vmovq  xmm3,QWORD PTR [r14+rax*8]
   50c4c:	c5 e1 73 fb 08       	vpslldq xmm3,xmm3,0x8
   50c51:	c5 e1 fc 1c 19       	vpaddb xmm3,xmm3,XMMWORD PTR [rcx+rbx*1]
   50c56:	c4 e2 69 00 d3       	vpshufb xmm2,xmm2,xmm3
   50c5b:	c5 e1 ef d8          	vpxor  xmm3,xmm3,xmm0
   50c5f:	c4 e2 71 00 cb       	vpshufb xmm1,xmm1,xmm3
   50c64:	c5 f1 eb ca          	vpor   xmm1,xmm1,xmm2
   50c68:	c4 81 7a 7f 0c 2b    	vmovdqu XMMWORD PTR [r11+r13*1],xmm1
   50c6e:	4a 8d 04 16          	lea    rax,[rsi+r10*1]
   50c72:	4d 89 f8             	mov    r8,r15
   50c75:	49 29 f0             	sub    r8,rsi
   50c78:	4d 8d 78 10          	lea    r15,[r8+0x10]
   50c7c:	49 8d 4d 20          	lea    rcx,[r13+0x20]
   50c80:	49 83 c5 10          	add    r13,0x10
   50c84:	48 39 d1             	cmp    rcx,rdx
   50c87:	0f 87 05 07 00 00    	ja     51392 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xdb2>
   50c8d:	49 83 c0 20          	add    r8,0x20
   50c91:	4c 3b 44 24 18       	cmp    r8,QWORD PTR [rsp+0x18]
   50c96:	0f 87 f6 06 00 00    	ja     51392 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xdb2>
   50c9c:	4a 8d 0c 16          	lea    rcx,[rsi+r10*1]
   50ca0:	48 83 c1 10          	add    rcx,0x10
   50ca4:	49 89 c2             	mov    r10,rax
   50ca7:	48 3b 4d 10          	cmp    rcx,QWORD PTR [rbp+0x10]
   50cab:	0f 86 6f ff ff ff    	jbe    50c20 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x640>
   50cb1:	e9 dc 06 00 00       	jmp    51392 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xdb2>
   50cb6:	45 31 f6             	xor    r14d,r14d
   50cb9:	4c 8d 3d c0 bc fc ff 	lea    r15,[rip+0xfffffffffffcbcc0]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50cc0:	4c 8d 2d b9 cc fc ff 	lea    r13,[rip+0xfffffffffffcccb9]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50cc7:	c5 e1 ef db          	vpxor  xmm3,xmm3,xmm3
   50ccb:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   50ccf:	45 31 d2             	xor    r10d,r10d
   50cd2:	31 f6                	xor    esi,esi
   50cd4:	4c 8b 44 24 20       	mov    r8,QWORD PTR [rsp+0x20]
   50cd9:	eb 1a                	jmp    50cf5 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x715>
   50cdb:	0f 1f 44 00 00       	nop    DWORD PTR [rax+rax*1+0x0]
   50ce0:	48 8d 86 00 04 00 00 	lea    rax,[rsi+0x400]
   50ce7:	48 8b 54 24 28       	mov    rdx,QWORD PTR [rsp+0x28]
   50cec:	48 39 d0             	cmp    rax,rdx
   50cef:	0f 87 2f f9 ff ff    	ja     50624 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x44>
   50cf5:	48 89 d0             	mov    rax,rdx
   50cf8:	48 29 f0             	sub    rax,rsi
   50cfb:	48 8b 4c 24 18       	mov    rcx,QWORD PTR [rsp+0x18]
   50d00:	4c 29 f1             	sub    rcx,r14
   50d03:	48 39 c8             	cmp    rax,rcx
   50d06:	48 0f 42 c8          	cmovb  rcx,rax
   50d0a:	48 8b 45 10          	mov    rax,QWORD PTR [rbp+0x10]
   50d0e:	4c 29 d0             	sub    rax,r10
   50d11:	48 39 c1             	cmp    rcx,rax
   50d14:	48 0f 42 c1          	cmovb  rax,rcx
   50d18:	48 3d ff 03 00 00    	cmp    rax,0x3ff
   50d1e:	0f 86 00 f9 ff ff    	jbe    50624 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x44>
   50d24:	48 25 00 ff ff ff    	and    rax,0xffffffffffffff00
   50d2a:	48 01 f0             	add    rax,rsi
   50d2d:	48 39 c6             	cmp    rsi,rax
   50d30:	73 ae                	jae    50ce0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x700>
   50d32:	48 89 44 24 38       	mov    QWORD PTR [rsp+0x38],rax
   50d37:	66 0f 1f 84 00 00 00 	nop    WORD PTR [rax+rax*1+0x0]
   50d3e:	00 00 
   50d40:	49 89 f4             	mov    r12,rsi
   50d43:	49 c1 ec 03          	shr    r12,0x3
   50d47:	42 8b 0c 27          	mov    ecx,DWORD PTR [rdi+r12*1]
   50d4b:	42 8b 5c 27 04       	mov    ebx,DWORD PTR [rdi+r12*1+0x4]
   50d50:	0f b7 d1             	movzx  edx,cx
   50d53:	f3 0f b8 d2          	popcnt edx,edx
   50d57:	44 0f b6 d9          	movzx  r11d,cl
   50d5b:	41 c1 e3 04          	shl    r11d,0x4
   50d5f:	89 c8                	mov    eax,ecx
   50d61:	c1 e8 0c             	shr    eax,0xc
   50d64:	25 f0 0f 00 00       	and    eax,0xff0
   50d69:	c4 81 79 6f 04 3b    	vmovdqa xmm0,XMMWORD PTR [r11+r15*1]
   50d6f:	c4 a3 7d 38 04 38 01 	vinserti128 ymm0,ymm0,XMMWORD PTR [rax+r15*1],0x1
   50d76:	45 31 db             	xor    r11d,r11d
   50d79:	f3 44 0f b8 d9       	popcnt r11d,ecx
   50d7e:	0f b6 c5             	movzx  eax,ch
   50d81:	c1 e9 18             	shr    ecx,0x18
   50d84:	c4 c2 79 59 54 cd 00 	vpbroadcastq xmm2,QWORD PTR [r13+rcx*8+0x0]
   50d8b:	c4 c2 79 59 64 c5 00 	vpbroadcastq xmm4,QWORD PTR [r13+rax*8+0x0]
   50d92:	c4 e3 5d 38 d2 01    	vinserti128 ymm2,ymm4,xmm2,0x1
   50d98:	c4 e3 65 02 d2 cc    	vpblendd ymm2,ymm3,ymm2,0xcc
   50d9e:	c5 ed fc c0          	vpaddb ymm0,ymm2,ymm0
   50da2:	4c 89 f0             	mov    rax,r14
   50da5:	48 29 d0             	sub    rax,rdx
   50da8:	c4 81 7a 6f 14 31    	vmovdqu xmm2,XMMWORD PTR [r9+r14*1]
   50dae:	c4 a3 6d 38 54 08 10 	vinserti128 ymm2,ymm2,XMMWORD PTR [rax+r9*1+0x10],0x1
   50db5:	01 
   50db6:	4b 8d 04 10          	lea    rax,[r8+r10*1]
   50dba:	c4 81 7a 6f 24 10    	vmovdqu xmm4,XMMWORD PTR [r8+r10*1]
   50dc0:	c4 e3 5d 38 24 02 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rdx+rax*1],0x1
   50dc7:	c4 e2 5d 00 e0       	vpshufb ymm4,ymm4,ymm0
   50dcc:	c5 fd ef c1          	vpxor  ymm0,ymm0,ymm1
   50dd0:	c4 e2 6d 00 c0       	vpshufb ymm0,ymm2,ymm0
   50dd5:	c5 fd eb c4          	vpor   ymm0,ymm0,ymm4
   50dd9:	c5 fd 7f 44 24 60    	vmovdqa YMMWORD PTR [rsp+0x60],ymm0
   50ddf:	4d 29 de             	sub    r14,r11
   50de2:	4d 01 da             	add    r10,r11
   50de5:	0f b7 c3             	movzx  eax,bx
   50de8:	31 d2                	xor    edx,edx
   50dea:	f3 0f b8 d0          	popcnt edx,eax
   50dee:	45 31 db             	xor    r11d,r11d
   50df1:	f3 44 0f b8 db       	popcnt r11d,ebx
   50df6:	0f b6 c3             	movzx  eax,bl
   50df9:	c1 e0 04             	shl    eax,0x4
   50dfc:	c4 a1 79 6f 04 38    	vmovdqa xmm0,XMMWORD PTR [rax+r15*1]
   50e02:	89 d8                	mov    eax,ebx
   50e04:	c1 e8 0c             	shr    eax,0xc
   50e07:	25 f0 0f 00 00       	and    eax,0xff0
   50e0c:	c4 a3 7d 38 04 38 01 	vinserti128 ymm0,ymm0,XMMWORD PTR [rax+r15*1],0x1
   50e13:	0f b6 c7             	movzx  eax,bh
   50e16:	c1 eb 18             	shr    ebx,0x18
   50e19:	c4 c2 79 59 54 dd 00 	vpbroadcastq xmm2,QWORD PTR [r13+rbx*8+0x0]
   50e20:	c4 c2 79 59 64 c5 00 	vpbroadcastq xmm4,QWORD PTR [r13+rax*8+0x0]
   50e27:	c4 e3 5d 38 d2 01    	vinserti128 ymm2,ymm4,xmm2,0x1
   50e2d:	c4 e3 65 02 d2 cc    	vpblendd ymm2,ymm3,ymm2,0xcc
   50e33:	c5 ed fc c0          	vpaddb ymm0,ymm2,ymm0
   50e37:	4c 89 f0             	mov    rax,r14
   50e3a:	48 29 d0             	sub    rax,rdx
   50e3d:	c4 81 7a 6f 54 31 20 	vmovdqu xmm2,XMMWORD PTR [r9+r14*1+0x20]
   50e44:	c4 a3 6d 38 54 08 30 	vinserti128 ymm2,ymm2,XMMWORD PTR [rax+r9*1+0x30],0x1
   50e4b:	01 
   50e4c:	4b 8d 04 10          	lea    rax,[r8+r10*1]
   50e50:	c4 81 7a 6f 24 10    	vmovdqu xmm4,XMMWORD PTR [r8+r10*1]
   50e56:	c4 e3 5d 38 24 02 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rdx+rax*1],0x1
   50e5d:	c4 e2 5d 00 e0       	vpshufb ymm4,ymm4,ymm0
   50e62:	c5 fd ef c1          	vpxor  ymm0,ymm0,ymm1
   50e66:	c4 e2 6d 00 c0       	vpshufb ymm0,ymm2,ymm0
   50e6b:	c5 fd eb c4          	vpor   ymm0,ymm0,ymm4
   50e6f:	c5 fd 7f 44 24 40    	vmovdqa YMMWORD PTR [rsp+0x40],ymm0
   50e75:	4d 29 de             	sub    r14,r11
   50e78:	4d 01 da             	add    r10,r11
   50e7b:	42 8b 5c 27 08       	mov    ebx,DWORD PTR [rdi+r12*1+0x8]
   50e80:	0f b7 c3             	movzx  eax,bx
   50e83:	31 d2                	xor    edx,edx
   50e85:	f3 0f b8 d0          	popcnt edx,eax
   50e89:	45 31 db             	xor    r11d,r11d
   50e8c:	f3 44 0f b8 db       	popcnt r11d,ebx
   50e91:	0f b6 c3             	movzx  eax,bl
   50e94:	c1 e0 04             	shl    eax,0x4
   50e97:	c4 a1 79 6f 04 38    	vmovdqa xmm0,XMMWORD PTR [rax+r15*1]
   50e9d:	89 d8                	mov    eax,ebx
   50e9f:	c1 e8 0c             	shr    eax,0xc
   50ea2:	25 f0 0f 00 00       	and    eax,0xff0
   50ea7:	c4 a3 7d 38 04 38 01 	vinserti128 ymm0,ymm0,XMMWORD PTR [rax+r15*1],0x1
   50eae:	0f b6 c7             	movzx  eax,bh
   50eb1:	c1 eb 18             	shr    ebx,0x18
   50eb4:	c4 c2 79 59 54 dd 00 	vpbroadcastq xmm2,QWORD PTR [r13+rbx*8+0x0]
   50ebb:	c4 c2 79 59 64 c5 00 	vpbroadcastq xmm4,QWORD PTR [r13+rax*8+0x0]
   50ec2:	c4 e3 5d 38 d2 01    	vinserti128 ymm2,ymm4,xmm2,0x1
   50ec8:	c4 e3 65 02 d2 cc    	vpblendd ymm2,ymm3,ymm2,0xcc
   50ece:	c5 ed fc c0          	vpaddb ymm0,ymm2,ymm0
   50ed2:	4c 89 f0             	mov    rax,r14
   50ed5:	48 29 d0             	sub    rax,rdx
   50ed8:	c4 81 7a 6f 54 31 40 	vmovdqu xmm2,XMMWORD PTR [r9+r14*1+0x40]
   50edf:	c4 a3 6d 38 54 08 50 	vinserti128 ymm2,ymm2,XMMWORD PTR [rax+r9*1+0x50],0x1
   50ee6:	01 
   50ee7:	4b 8d 04 10          	lea    rax,[r8+r10*1]
   50eeb:	c4 81 7a 6f 24 10    	vmovdqu xmm4,XMMWORD PTR [r8+r10*1]
   50ef1:	c4 e3 5d 38 24 02 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rdx+rax*1],0x1
   50ef8:	c4 e2 5d 00 e0       	vpshufb ymm4,ymm4,ymm0
   50efd:	c5 fd ef c1          	vpxor  ymm0,ymm0,ymm1
   50f01:	c4 e2 6d 00 c0       	vpshufb ymm0,ymm2,ymm0
   50f06:	c5 fd eb e4          	vpor   ymm4,ymm0,ymm4
   50f0a:	4d 29 de             	sub    r14,r11
   50f0d:	4d 01 da             	add    r10,r11
   50f10:	42 8b 5c 27 0c       	mov    ebx,DWORD PTR [rdi+r12*1+0xc]
   50f15:	0f b7 c3             	movzx  eax,bx
   50f18:	31 d2                	xor    edx,edx
   50f1a:	f3 0f b8 d0          	popcnt edx,eax
   50f1e:	45 31 db             	xor    r11d,r11d
   50f21:	f3 44 0f b8 db       	popcnt r11d,ebx
   50f26:	0f b6 c3             	movzx  eax,bl
   50f29:	c1 e0 04             	shl    eax,0x4
   50f2c:	c4 a1 79 6f 04 38    	vmovdqa xmm0,XMMWORD PTR [rax+r15*1]
   50f32:	89 d8                	mov    eax,ebx
   50f34:	c1 e8 0c             	shr    eax,0xc
   50f37:	25 f0 0f 00 00       	and    eax,0xff0
   50f3c:	c4 a3 7d 38 04 38 01 	vinserti128 ymm0,ymm0,XMMWORD PTR [rax+r15*1],0x1
   50f43:	0f b6 c7             	movzx  eax,bh
   50f46:	c1 eb 18             	shr    ebx,0x18
   50f49:	c4 c2 79 59 54 dd 00 	vpbroadcastq xmm2,QWORD PTR [r13+rbx*8+0x0]
   50f50:	c4 c2 79 59 6c c5 00 	vpbroadcastq xmm5,QWORD PTR [r13+rax*8+0x0]
   50f57:	c4 e3 55 38 d2 01    	vinserti128 ymm2,ymm5,xmm2,0x1
   50f5d:	c4 e3 65 02 d2 cc    	vpblendd ymm2,ymm3,ymm2,0xcc
   50f63:	c5 ed fc c0          	vpaddb ymm0,ymm2,ymm0
   50f67:	4c 89 f0             	mov    rax,r14
   50f6a:	48 29 d0             	sub    rax,rdx
   50f6d:	c4 81 7a 6f 54 31 60 	vmovdqu xmm2,XMMWORD PTR [r9+r14*1+0x60]
   50f74:	c4 a3 6d 38 54 08 70 	vinserti128 ymm2,ymm2,XMMWORD PTR [rax+r9*1+0x70],0x1
   50f7b:	01 
   50f7c:	4b 8d 04 10          	lea    rax,[r8+r10*1]
   50f80:	c4 81 7a 6f 2c 10    	vmovdqu xmm5,XMMWORD PTR [r8+r10*1]
   50f86:	c4 e3 55 38 2c 02 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [rdx+rax*1],0x1
   50f8d:	c4 e2 55 00 e8       	vpshufb ymm5,ymm5,ymm0
   50f92:	c5 fd ef c1          	vpxor  ymm0,ymm0,ymm1
   50f96:	c4 e2 6d 00 c0       	vpshufb ymm0,ymm2,ymm0
   50f9b:	c5 fd eb ed          	vpor   ymm5,ymm0,ymm5
   50f9f:	4d 29 de             	sub    r14,r11
   50fa2:	4d 01 da             	add    r10,r11
   50fa5:	42 8b 5c 27 10       	mov    ebx,DWORD PTR [rdi+r12*1+0x10]
   50faa:	0f b7 c3             	movzx  eax,bx
   50fad:	31 d2                	xor    edx,edx
   50faf:	f3 0f b8 d0          	popcnt edx,eax
   50fb3:	45 31 db             	xor    r11d,r11d
   50fb6:	f3 44 0f b8 db       	popcnt r11d,ebx
   50fbb:	0f b6 c3             	movzx  eax,bl
   50fbe:	c1 e0 04             	shl    eax,0x4
   50fc1:	c4 a1 79 6f 04 38    	vmovdqa xmm0,XMMWORD PTR [rax+r15*1]
   50fc7:	89 d8                	mov    eax,ebx
   50fc9:	c1 e8 0c             	shr    eax,0xc
   50fcc:	25 f0 0f 00 00       	and    eax,0xff0
   50fd1:	c4 a3 7d 38 04 38 01 	vinserti128 ymm0,ymm0,XMMWORD PTR [rax+r15*1],0x1
   50fd8:	0f b6 c7             	movzx  eax,bh
   50fdb:	c1 eb 18             	shr    ebx,0x18
   50fde:	c4 c2 79 59 54 dd 00 	vpbroadcastq xmm2,QWORD PTR [r13+rbx*8+0x0]
   50fe5:	c4 c2 79 59 74 c5 00 	vpbroadcastq xmm6,QWORD PTR [r13+rax*8+0x0]
   50fec:	c4 e3 4d 38 d2 01    	vinserti128 ymm2,ymm6,xmm2,0x1
   50ff2:	c4 e3 65 02 d2 cc    	vpblendd ymm2,ymm3,ymm2,0xcc
   50ff8:	c5 ed fc c0          	vpaddb ymm0,ymm2,ymm0
   50ffc:	4c 89 f0             	mov    rax,r14
   50fff:	48 29 d0             	sub    rax,rdx
   51002:	c4 81 7a 6f 94 31 80 	vmovdqu xmm2,XMMWORD PTR [r9+r14*1+0x80]
   51009:	00 00 00 
   5100c:	c4 a3 6d 38 94 08 90 	vinserti128 ymm2,ymm2,XMMWORD PTR [rax+r9*1+0x90],0x1
   51013:	00 00 00 01 
   51017:	4b 8d 04 10          	lea    rax,[r8+r10*1]
   5101b:	c4 81 7a 6f 34 10    	vmovdqu xmm6,XMMWORD PTR [r8+r10*1]
   51021:	c4 e3 4d 38 34 02 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [rdx+rax*1],0x1
   51028:	c4 e2 4d 00 f0       	vpshufb ymm6,ymm6,ymm0
   5102d:	c5 fd ef c1          	vpxor  ymm0,ymm0,ymm1
   51031:	c4 e2 6d 00 c0       	vpshufb ymm0,ymm2,ymm0
   51036:	c5 fd eb f6          	vpor   ymm6,ymm0,ymm6
   5103a:	4d 29 de             	sub    r14,r11
   5103d:	4d 01 da             	add    r10,r11
   51040:	42 8b 44 27 14       	mov    eax,DWORD PTR [rdi+r12*1+0x14]
   51045:	0f b7 c8             	movzx  ecx,ax
   51048:	31 d2                	xor    edx,edx
   5104a:	f3 0f b8 d1          	popcnt edx,ecx
   5104e:	31 db                	xor    ebx,ebx
   51050:	f3 0f b8 d8          	popcnt ebx,eax
   51054:	0f b6 c8             	movzx  ecx,al
   51057:	c1 e1 04             	shl    ecx,0x4
   5105a:	c4 a1 79 6f 04 39    	vmovdqa xmm0,XMMWORD PTR [rcx+r15*1]
   51060:	89 c1                	mov    ecx,eax
   51062:	c1 e9 0c             	shr    ecx,0xc
   51065:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   5106b:	c4 a3 7d 38 3c 39 01 	vinserti128 ymm7,ymm0,XMMWORD PTR [rcx+r15*1],0x1
   51072:	0f b6 cc             	movzx  ecx,ah
   51075:	c1 e8 18             	shr    eax,0x18
   51078:	c4 c2 79 59 44 c5 00 	vpbroadcastq xmm0,QWORD PTR [r13+rax*8+0x0]
   5107f:	c4 c2 79 59 54 cd 00 	vpbroadcastq xmm2,QWORD PTR [r13+rcx*8+0x0]
   51086:	4c 89 f0             	mov    rax,r14
   51089:	48 29 d0             	sub    rax,rdx
   5108c:	c4 01 7a 6f 84 31 a0 	vmovdqu xmm8,XMMWORD PTR [r9+r14*1+0xa0]
   51093:	00 00 00 
   51096:	c4 23 3d 38 84 08 b0 	vinserti128 ymm8,ymm8,XMMWORD PTR [rax+r9*1+0xb0],0x1
   5109d:	00 00 00 01 
   510a1:	4b 8d 04 10          	lea    rax,[r8+r10*1]
   510a5:	c4 01 7a 6f 0c 10    	vmovdqu xmm9,XMMWORD PTR [r8+r10*1]
   510ab:	c4 63 35 38 0c 02 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [rdx+rax*1],0x1
   510b2:	c4 63 6d 38 d0 01    	vinserti128 ymm10,ymm2,xmm0,0x1
   510b8:	49 29 de             	sub    r14,rbx
   510bb:	49 01 da             	add    r10,rbx
   510be:	42 8b 5c 27 18       	mov    ebx,DWORD PTR [rdi+r12*1+0x18]
   510c3:	0f b7 c3             	movzx  eax,bx
   510c6:	0f b6 cb             	movzx  ecx,bl
   510c9:	c1 e1 04             	shl    ecx,0x4
   510cc:	c4 a1 79 6f 04 39    	vmovdqa xmm0,XMMWORD PTR [rcx+r15*1]
   510d2:	89 d9                	mov    ecx,ebx
   510d4:	c1 e9 0c             	shr    ecx,0xc
   510d7:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   510dd:	c4 23 7d 38 1c 39 01 	vinserti128 ymm11,ymm0,XMMWORD PTR [rcx+r15*1],0x1
   510e4:	f3 0f b8 c0          	popcnt eax,eax
   510e8:	0f b6 cf             	movzx  ecx,bh
   510eb:	c4 42 79 59 64 cd 00 	vpbroadcastq xmm12,QWORD PTR [r13+rcx*8+0x0]
   510f2:	4b 8d 0c 10          	lea    rcx,[r8+r10*1]
   510f6:	c4 81 7a 6f 04 10    	vmovdqu xmm0,XMMWORD PTR [r8+r10*1]
   510fc:	c4 63 7d 38 2c 08 01 	vinserti128 ymm13,ymm0,XMMWORD PTR [rax+rcx*1],0x1
   51103:	4c 89 f1             	mov    rcx,r14
   51106:	48 29 c1             	sub    rcx,rax
   51109:	31 c0                	xor    eax,eax
   5110b:	f3 0f b8 c3          	popcnt eax,ebx
   5110f:	c4 81 7a 6f 84 31 c0 	vmovdqu xmm0,XMMWORD PTR [r9+r14*1+0xc0]
   51116:	00 00 00 
   51119:	c4 23 7d 38 b4 09 d0 	vinserti128 ymm14,ymm0,XMMWORD PTR [rcx+r9*1+0xd0],0x1
   51120:	00 00 00 01 
   51124:	49 29 c6             	sub    r14,rax
   51127:	49 01 c2             	add    r10,rax
   5112a:	42 8b 44 27 1c       	mov    eax,DWORD PTR [rdi+r12*1+0x1c]
   5112f:	0f b7 c8             	movzx  ecx,ax
   51132:	f3 44 0f b8 d9       	popcnt r11d,ecx
   51137:	0f b6 c8             	movzx  ecx,al
   5113a:	c1 e1 04             	shl    ecx,0x4
   5113d:	c4 a1 79 6f 04 39    	vmovdqa xmm0,XMMWORD PTR [rcx+r15*1]
   51143:	89 c1                	mov    ecx,eax
   51145:	c1 e9 0c             	shr    ecx,0xc
   51148:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   5114e:	c4 23 7d 38 3c 39 01 	vinserti128 ymm15,ymm0,XMMWORD PTR [rcx+r15*1],0x1
   51155:	0f b6 cc             	movzx  ecx,ah
   51158:	c4 c2 79 59 44 cd 00 	vpbroadcastq xmm0,QWORD PTR [r13+rcx*8+0x0]
   5115f:	4b 8d 0c 10          	lea    rcx,[r8+r10*1]
   51163:	c4 81 7a 6f 14 10    	vmovdqu xmm2,XMMWORD PTR [r8+r10*1]
   51169:	c4 c3 6d 38 14 0b 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [r11+rcx*1],0x1
   51170:	4c 89 f1             	mov    rcx,r14
   51173:	4c 29 d9             	sub    rcx,r11
   51176:	48 8b 55 18          	mov    rdx,QWORD PTR [rbp+0x18]
   5117a:	c4 43 65 02 d2 cc    	vpblendd ymm10,ymm3,ymm10,0xcc
   51180:	c5 ad fc ff          	vpaddb ymm7,ymm10,ymm7
   51184:	c4 01 7a 6f 94 31 e0 	vmovdqu xmm10,XMMWORD PTR [r9+r14*1+0xe0]
   5118b:	00 00 00 
   5118e:	c4 23 2d 38 94 09 f0 	vinserti128 ymm10,ymm10,XMMWORD PTR [rcx+r9*1+0xf0],0x1
   51195:	00 00 00 01 
   51199:	31 c9                	xor    ecx,ecx
   5119b:	f3 0f b8 c8          	popcnt ecx,eax
   5119f:	49 29 ce             	sub    r14,rcx
   511a2:	49 01 ca             	add    r10,rcx
   511a5:	c4 62 35 00 cf       	vpshufb ymm9,ymm9,ymm7
   511aa:	c5 c5 ef f9          	vpxor  ymm7,ymm7,ymm1
   511ae:	c4 e2 3d 00 ff       	vpshufb ymm7,ymm8,ymm7
   511b3:	c5 b5 eb ff          	vpor   ymm7,ymm9,ymm7
   511b7:	c1 eb 18             	shr    ebx,0x18
   511ba:	c4 42 79 59 44 dd 00 	vpbroadcastq xmm8,QWORD PTR [r13+rbx*8+0x0]
   511c1:	c4 43 1d 38 c0 01    	vinserti128 ymm8,ymm12,xmm8,0x1
   511c7:	c4 43 65 02 c0 cc    	vpblendd ymm8,ymm3,ymm8,0xcc
   511cd:	c4 41 3d fc c3       	vpaddb ymm8,ymm8,ymm11
   511d2:	c4 42 15 00 c8       	vpshufb ymm9,ymm13,ymm8
   511d7:	c5 3d ef c1          	vpxor  ymm8,ymm8,ymm1
   511db:	c4 42 0d 00 c0       	vpshufb ymm8,ymm14,ymm8
   511e0:	c4 41 3d eb c1       	vpor   ymm8,ymm8,ymm9
   511e5:	c1 e8 18             	shr    eax,0x18
   511e8:	c4 42 79 59 4c c5 00 	vpbroadcastq xmm9,QWORD PTR [r13+rax*8+0x0]
   511ef:	48 8b 44 24 38       	mov    rax,QWORD PTR [rsp+0x38]
   511f4:	c4 c3 7d 38 c1 01    	vinserti128 ymm0,ymm0,xmm9,0x1
   511fa:	c4 e3 65 02 c0 cc    	vpblendd ymm0,ymm3,ymm0,0xcc
   51200:	c5 85 fc c0          	vpaddb ymm0,ymm15,ymm0
   51204:	c4 e2 6d 00 d0       	vpshufb ymm2,ymm2,ymm0
   51209:	c5 fd ef c1          	vpxor  ymm0,ymm0,ymm1
   5120d:	c4 e2 2d 00 c0       	vpshufb ymm0,ymm10,ymm0
   51212:	c5 fd eb c2          	vpor   ymm0,ymm0,ymm2
   51216:	49 81 c6 00 01 00 00 	add    r14,0x100
   5121d:	c5 fc 28 54 24 60    	vmovaps ymm2,YMMWORD PTR [rsp+0x60]
   51223:	c5 fc 11 14 32       	vmovups YMMWORD PTR [rdx+rsi*1],ymm2
   51228:	c5 fd 6f 54 24 40    	vmovdqa ymm2,YMMWORD PTR [rsp+0x40]
   5122e:	c5 fe 7f 54 32 20    	vmovdqu YMMWORD PTR [rdx+rsi*1+0x20],ymm2
   51234:	c5 fe 7f 64 32 40    	vmovdqu YMMWORD PTR [rdx+rsi*1+0x40],ymm4
   5123a:	c5 fe 7f 6c 32 60    	vmovdqu YMMWORD PTR [rdx+rsi*1+0x60],ymm5
   51240:	c5 fe 7f b4 32 80 00 	vmovdqu YMMWORD PTR [rdx+rsi*1+0x80],ymm6
   51247:	00 00 
   51249:	c5 fe 7f bc 32 a0 00 	vmovdqu YMMWORD PTR [rdx+rsi*1+0xa0],ymm7
   51250:	00 00 
   51252:	c5 7e 7f 84 32 c0 00 	vmovdqu YMMWORD PTR [rdx+rsi*1+0xc0],ymm8
   51259:	00 00 
   5125b:	c5 fe 7f 84 32 e0 00 	vmovdqu YMMWORD PTR [rdx+rsi*1+0xe0],ymm0
   51262:	00 00 
   51264:	48 81 c6 00 01 00 00 	add    rsi,0x100
   5126b:	48 39 c6             	cmp    rsi,rax
   5126e:	0f 82 cc fa ff ff    	jb     50d40 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x760>
   51274:	e9 67 fa ff ff       	jmp    50ce0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x700>
   51279:	4c 8d 1d 00 b7 fc ff 	lea    r11,[rip+0xfffffffffffcb700]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   51280:	48 8d 1d f9 c6 fc ff 	lea    rbx,[rip+0xfffffffffffcc6f9]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   51287:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5128b:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   5128f:	4c 8b 44 24 20       	mov    r8,QWORD PTR [rsp+0x20]
   51294:	66 66 66 2e 0f 1f 84 	data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   5129b:	00 00 00 00 00 
   512a0:	48 89 f0             	mov    rax,rsi
   512a3:	48 c1 e8 03          	shr    rax,0x3
   512a7:	8b 04 07             	mov    eax,DWORD PTR [rdi+rax*1]
   512aa:	0f b7 c8             	movzx  ecx,ax
   512ad:	45 31 e4             	xor    r12d,r12d
   512b0:	f3 44 0f b8 e1       	popcnt r12d,ecx
   512b5:	4d 8d 7e 20          	lea    r15,[r14+0x20]
   512b9:	4c 89 f9             	mov    rcx,r15
   512bc:	4c 29 e1             	sub    rcx,r12
   512bf:	48 3b 4c 24 18       	cmp    rcx,QWORD PTR [rsp+0x18]
   512c4:	0f 87 0b f9 ff ff    	ja     50bd5 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5f5>
   512ca:	4b 8d 0c 22          	lea    rcx,[r10+r12*1]
   512ce:	48 83 c1 10          	add    rcx,0x10
   512d2:	48 3b 4d 10          	cmp    rcx,QWORD PTR [rbp+0x10]
   512d6:	0f 87 f9 f8 ff ff    	ja     50bd5 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5f5>
   512dc:	0f b6 c8             	movzx  ecx,al
   512df:	c1 e1 04             	shl    ecx,0x4
   512e2:	c4 a1 79 6f 14 19    	vmovdqa xmm2,XMMWORD PTR [rcx+r11*1]
   512e8:	89 c1                	mov    ecx,eax
   512ea:	c1 e9 0c             	shr    ecx,0xc
   512ed:	81 e1 f0 0f 00 00    	and    ecx,0xff0
   512f3:	c4 a3 6d 38 14 19 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [rcx+r11*1],0x1
   512fa:	89 c1                	mov    ecx,eax
   512fc:	c1 e9 18             	shr    ecx,0x18
   512ff:	c4 e2 79 59 1c cb    	vpbroadcastq xmm3,QWORD PTR [rbx+rcx*8]
   51305:	4b 8d 0c 22          	lea    rcx,[r10+r12*1]
   51309:	c4 81 7a 6f 24 10    	vmovdqu xmm4,XMMWORD PTR [r8+r10*1]
   5130f:	c4 c3 5d 38 24 08 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [r8+rcx*1],0x1
   51316:	0f b6 cc             	movzx  ecx,ah
   51319:	c4 e2 79 59 2c cb    	vpbroadcastq xmm5,QWORD PTR [rbx+rcx*8]
   5131f:	c4 81 7a 6f 34 31    	vmovdqu xmm6,XMMWORD PTR [r9+r14*1]
   51325:	4d 29 e6             	sub    r14,r12
   51328:	c4 e3 55 38 db 01    	vinserti128 ymm3,ymm5,xmm3,0x1
   5132e:	c4 e3 7d 02 db cc    	vpblendd ymm3,ymm0,ymm3,0xcc
   51334:	c5 e5 fc d2          	vpaddb ymm2,ymm3,ymm2
   51338:	c4 83 4d 38 5c 31 10 	vinserti128 ymm3,ymm6,XMMWORD PTR [r9+r14*1+0x10],0x1
   5133f:	01 
   51340:	c4 e2 5d 00 e2       	vpshufb ymm4,ymm4,ymm2
   51345:	c5 ed ef d1          	vpxor  ymm2,ymm2,ymm1
   51349:	c4 e2 65 00 d2       	vpshufb ymm2,ymm3,ymm2
   5134e:	c5 ed eb d4          	vpor   ymm2,ymm2,ymm4
   51352:	48 8b 4d 18          	mov    rcx,QWORD PTR [rbp+0x18]
   51356:	c5 fe 7f 14 31       	vmovdqu YMMWORD PTR [rcx+rsi*1],ymm2
   5135b:	f3 0f b8 c0          	popcnt eax,eax
   5135f:	49 01 c2             	add    r10,rax
   51362:	49 29 c7             	sub    r15,rax
   51365:	4c 8d 6e 20          	lea    r13,[rsi+0x20]
   51369:	48 83 c6 40          	add    rsi,0x40
   5136d:	4d 89 fe             	mov    r14,r15
   51370:	48 39 d6             	cmp    rsi,rdx
   51373:	4c 89 ee             	mov    rsi,r13
   51376:	0f 86 24 ff ff ff    	jbe    512a0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xcc0>
   5137c:	e9 5a f8 ff ff       	jmp    50bdb <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5fb>
   51381:	4c 89 d0             	mov    rax,r10
   51384:	eb 0c                	jmp    51392 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xdb2>
   51386:	4c 89 d0             	mov    rax,r10
   51389:	4c 8b 64 24 20       	mov    r12,QWORD PTR [rsp+0x20]
   5138e:	4c 8b 5d 18          	mov    r11,QWORD PTR [rbp+0x18]
   51392:	48 89 d1             	mov    rcx,rdx
   51395:	4c 29 e9             	sub    rcx,r13
   51398:	48 8d 34 08          	lea    rsi,[rax+rcx*1]
   5139c:	48 3b 75 10          	cmp    rsi,QWORD PTR [rbp+0x10]
   513a0:	77 74                	ja     51416 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe36>
   513a2:	4c 01 f9             	add    rcx,r15
   513a5:	48 3b 4c 24 18       	cmp    rcx,QWORD PTR [rsp+0x18]
   513aa:	77 6a                	ja     51416 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe36>
   513ac:	4c 39 ea             	cmp    rdx,r13
   513af:	48 8b 74 24 30       	mov    rsi,QWORD PTR [rsp+0x30]
   513b4:	0f 86 d5 00 00 00    	jbe    5148f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xeaf>
   513ba:	66 0f 1f 44 00 00    	nop    WORD PTR [rax+rax*1+0x0]
   513c0:	4d 89 e8             	mov    r8,r13
   513c3:	49 c1 e8 03          	shr    r8,0x3
   513c7:	49 39 f0             	cmp    r8,rsi
   513ca:	0f 83 e4 00 00 00    	jae    514b4 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xed4>
   513d0:	44 89 e9             	mov    ecx,r13d
   513d3:	80 e1 07             	and    cl,0x7
   513d6:	41 b3 01             	mov    r11b,0x1
   513d9:	41 d2 e3             	shl    r11b,cl
   513dc:	31 c9                	xor    ecx,ecx
   513de:	45 31 d2             	xor    r10d,r10d
   513e1:	46 84 1c 07          	test   BYTE PTR [rdi+r8*1],r11b
   513e5:	4f 8d 1c 39          	lea    r11,[r9+r15*1]
   513e9:	4d 8d 04 04          	lea    r8,[r12+rax*1]
   513ed:	4d 0f 45 d8          	cmovne r11,r8
   513f1:	0f 94 c1             	sete   cl
   513f4:	41 0f 95 c2          	setne  r10b
   513f8:	4c 01 d0             	add    rax,r10
   513fb:	49 01 cf             	add    r15,rcx
   513fe:	41 0f b6 0b          	movzx  ecx,BYTE PTR [r11]
   51402:	48 8b 55 18          	mov    rdx,QWORD PTR [rbp+0x18]
   51406:	42 88 0c 2a          	mov    BYTE PTR [rdx+r13*1],cl
   5140a:	49 ff c5             	inc    r13
   5140d:	4c 39 6c 24 28       	cmp    QWORD PTR [rsp+0x28],r13
   51412:	75 ac                	jne    513c0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xde0>
   51414:	eb 79                	jmp    5148f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xeaf>
   51416:	4c 39 ea             	cmp    rdx,r13
   51419:	48 8b 74 24 30       	mov    rsi,QWORD PTR [rsp+0x30]
   5141e:	77 24                	ja     51444 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe64>
   51420:	eb 6d                	jmp    5148f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xeaf>
   51422:	66 66 66 66 66 2e 0f 	data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   51429:	1f 84 00 00 00 00 00 
   51430:	41 0f b6 0c 04       	movzx  ecx,BYTE PTR [r12+rax*1]
   51435:	43 88 0c 2b          	mov    BYTE PTR [r11+r13*1],cl
   51439:	48 ff c0             	inc    rax
   5143c:	49 ff c5             	inc    r13
   5143f:	4c 39 ea             	cmp    rdx,r13
   51442:	74 4b                	je     5148f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xeaf>
   51444:	4c 89 e9             	mov    rcx,r13
   51447:	48 c1 e9 03          	shr    rcx,0x3
   5144b:	48 39 f1             	cmp    rcx,rsi
   5144e:	73 51                	jae    514a1 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xec1>
   51450:	0f b6 0c 0f          	movzx  ecx,BYTE PTR [rdi+rcx*1]
   51454:	45 89 e8             	mov    r8d,r13d
   51457:	41 83 e0 07          	and    r8d,0x7
   5145b:	44 0f a3 c1          	bt     ecx,r8d
   5145f:	73 0f                	jae    51470 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe90>
   51461:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   51465:	72 c9                	jb     51430 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe50>
   51467:	31 c9                	xor    ecx,ecx
   51469:	eb ca                	jmp    51435 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe55>
   5146b:	0f 1f 44 00 00       	nop    DWORD PTR [rax+rax*1+0x0]
   51470:	4c 3b 7c 24 18       	cmp    r15,QWORD PTR [rsp+0x18]
   51475:	73 07                	jae    5147e <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe9e>
   51477:	43 0f b6 0c 39       	movzx  ecx,BYTE PTR [r9+r15*1]
   5147c:	eb 02                	jmp    51480 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xea0>
   5147e:	31 c9                	xor    ecx,ecx
   51480:	43 88 0c 2b          	mov    BYTE PTR [r11+r13*1],cl
   51484:	49 ff c7             	inc    r15
   51487:	49 ff c5             	inc    r13
   5148a:	4c 39 ea             	cmp    rdx,r13
   5148d:	75 b5                	jne    51444 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0xe64>
   5148f:	48 8d 65 d8          	lea    rsp,[rbp-0x28]
   51493:	5b                   	pop    rbx
   51494:	41 5c                	pop    r12
   51496:	41 5d                	pop    r13
   51498:	41 5e                	pop    r14
   5149a:	41 5f                	pop    r15
   5149c:	5d                   	pop    rbp
   5149d:	c5 f8 77             	vzeroupper
   514a0:	c3                   	ret
   514a1:	48 8d 15 50 23 09 00 	lea    rdx,[rip+0x92350]        # e37f8 <__dso_handle+0xb98>
   514a8:	48 89 cf             	mov    rdi,rcx
   514ab:	c5 f8 77             	vzeroupper
   514ae:	ff 15 34 8b 09 00    	call   QWORD PTR [rip+0x98b34]        # e9fe8 <_DYNAMIC+0x270>
   514b4:	48 8d 15 55 23 09 00 	lea    rdx,[rip+0x92355]        # e3810 <__dso_handle+0xbb0>
   514bb:	4c 89 c7             	mov    rdi,r8
   514be:	c5 f8 77             	vzeroupper
   514c1:	ff 15 21 8b 09 00    	call   QWORD PTR [rip+0x98b21]        # e9fe8 <_DYNAMIC+0x270>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
