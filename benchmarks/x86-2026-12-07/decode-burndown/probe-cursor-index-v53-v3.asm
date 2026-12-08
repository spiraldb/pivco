
target/x86-prs/bin/probe-cursor-index-v53-v3:     file format elf64-x86-64


Disassembly of section .text:

00000000000505e0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2>:
   505e0:	55                   	push   rbp
   505e1:	48 89 e5             	mov    rbp,rsp
   505e4:	41 57                	push   r15
   505e6:	41 56                	push   r14
   505e8:	41 55                	push   r13
   505ea:	41 54                	push   r12
   505ec:	53                   	push   rbx
   505ed:	48 83 ec 58          	sub    rsp,0x58
   505f1:	48 89 4d c8          	mov    QWORD PTR [rbp-0x38],rcx
   505f5:	48 89 7d c0          	mov    QWORD PTR [rbp-0x40],rdi
   505f9:	48 81 fa 00 01 00 00 	cmp    rdx,0x100
   50600:	0f 92 c0             	setb   al
   50603:	4c 89 45 d0          	mov    QWORD PTR [rbp-0x30],r8
   50607:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   5060e:	0f 92 c1             	setb   cl
   50611:	08 c1                	or     cl,al
   50613:	48 81 7d 10 00 01 00 	cmp    QWORD PTR [rbp+0x10],0x100
   5061a:	00 
   5061b:	0f 92 c0             	setb   al
   5061e:	08 c8                	or     al,cl
   50620:	74 19                	je     5063b <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5b>
   50622:	31 ff                	xor    edi,edi
   50624:	45 31 db             	xor    r11d,r11d
   50627:	31 c0                	xor    eax,eax
   50629:	48 8d 4f 20          	lea    rcx,[rdi+0x20]
   5062d:	48 39 d1             	cmp    rcx,rdx
   50630:	0f 87 5c 06 00 00    	ja     50c92 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6b2>
   50636:	e9 44 07 00 00       	jmp    50d7f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x79f>
   5063b:	48 89 55 b8          	mov    QWORD PTR [rbp-0x48],rdx
   5063f:	48 89 75 b0          	mov    QWORD PTR [rbp-0x50],rsi
   50643:	45 31 ff             	xor    r15d,r15d
   50646:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5064a:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   5064e:	45 31 db             	xor    r11d,r11d
   50651:	66 66 66 66 66 66 2e 	data16 data16 data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   50658:	0f 1f 84 00 00 00 00 
   5065f:	00 
   50660:	4c 89 d8             	mov    rax,r11
   50663:	4d 89 fc             	mov    r12,r15
   50666:	49 c1 ec 03          	shr    r12,0x3
   5066a:	4c 8b 5d c0          	mov    r11,QWORD PTR [rbp-0x40]
   5066e:	43 8b 0c 23          	mov    ecx,DWORD PTR [r11+r12*1]
   50672:	43 8b 54 23 04       	mov    edx,DWORD PTR [r11+r12*1+0x4]
   50677:	0f b7 f1             	movzx  esi,cx
   5067a:	f3 0f b8 f6          	popcnt esi,esi
   5067e:	0f b6 f9             	movzx  edi,cl
   50681:	c1 e7 04             	shl    edi,0x4
   50684:	41 89 c8             	mov    r8d,ecx
   50687:	41 c1 e8 0c          	shr    r8d,0xc
   5068b:	41 81 e0 f0 0f 00 00 	and    r8d,0xff0
   50692:	4c 8d 35 e7 c2 fc ff 	lea    r14,[rip+0xfffffffffffcc2e7]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50699:	c4 a1 79 6f 14 37    	vmovdqa xmm2,XMMWORD PTR [rdi+r14*1]
   5069f:	c4 83 6d 38 14 30 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [r8+r14*1],0x1
   506a6:	31 db                	xor    ebx,ebx
   506a8:	f3 0f b8 d9          	popcnt ebx,ecx
   506ac:	0f b6 fd             	movzx  edi,ch
   506af:	c1 e9 18             	shr    ecx,0x18
   506b2:	4c 8d 15 c7 d2 fc ff 	lea    r10,[rip+0xfffffffffffcd2c7]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   506b9:	c4 c2 79 59 1c ca    	vpbroadcastq xmm3,QWORD PTR [r10+rcx*8]
   506bf:	c4 c2 79 59 24 fa    	vpbroadcastq xmm4,QWORD PTR [r10+rdi*8]
   506c5:	c4 e3 5d 38 db 01    	vinserti128 ymm3,ymm4,xmm3,0x1
   506cb:	c4 e3 7d 02 db cc    	vpblendd ymm3,ymm0,ymm3,0xcc
   506d1:	c5 e5 fc d2          	vpaddb ymm2,ymm3,ymm2
   506d5:	49 89 c5             	mov    r13,rax
   506d8:	49 f7 dd             	neg    r13
   506db:	4d 89 ca             	mov    r10,r9
   506de:	4c 8b 4d c8          	mov    r9,QWORD PTR [rbp-0x38]
   506e2:	4c 89 c9             	mov    rcx,r9
   506e5:	48 29 c1             	sub    rcx,rax
   506e8:	4c 89 ef             	mov    rdi,r13
   506eb:	48 29 f7             	sub    rdi,rsi
   506ee:	4c 01 cf             	add    rdi,r9
   506f1:	c4 a1 7a 6f 1c 39    	vmovdqu xmm3,XMMWORD PTR [rcx+r15*1]
   506f7:	c4 c3 65 38 5c 3f 10 	vinserti128 ymm3,ymm3,XMMWORD PTR [r15+rdi*1+0x10],0x1
   506fe:	01 
   506ff:	49 8d 0c 02          	lea    rcx,[r10+rax*1]
   50703:	c4 c1 7a 6f 24 02    	vmovdqu xmm4,XMMWORD PTR [r10+rax*1]
   50709:	c4 e3 5d 38 24 0e 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rsi+rcx*1],0x1
   50710:	c4 e2 5d 00 e2       	vpshufb ymm4,ymm4,ymm2
   50715:	c5 ed ef d1          	vpxor  ymm2,ymm2,ymm1
   50719:	c4 e2 65 00 d2       	vpshufb ymm2,ymm3,ymm2
   5071e:	c5 ed eb d4          	vpor   ymm2,ymm2,ymm4
   50722:	48 89 45 80          	mov    QWORD PTR [rbp-0x80],rax
   50726:	48 8d 34 18          	lea    rsi,[rax+rbx*1]
   5072a:	0f b7 ca             	movzx  ecx,dx
   5072d:	31 ff                	xor    edi,edi
   5072f:	f3 0f b8 f9          	popcnt edi,ecx
   50733:	31 c0                	xor    eax,eax
   50735:	f3 0f b8 c2          	popcnt eax,edx
   50739:	0f b6 ca             	movzx  ecx,dl
   5073c:	c1 e1 04             	shl    ecx,0x4
   5073f:	41 89 d0             	mov    r8d,edx
   50742:	41 c1 e8 0c          	shr    r8d,0xc
   50746:	41 81 e0 f0 0f 00 00 	and    r8d,0xff0
   5074d:	c4 a1 79 6f 1c 31    	vmovdqa xmm3,XMMWORD PTR [rcx+r14*1]
   50753:	c4 83 65 38 1c 30 01 	vinserti128 ymm3,ymm3,XMMWORD PTR [r8+r14*1],0x1
   5075a:	0f b6 ce             	movzx  ecx,dh
   5075d:	c1 ea 18             	shr    edx,0x18
   50760:	4c 8d 05 19 d2 fc ff 	lea    r8,[rip+0xfffffffffffcd219]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50767:	c4 c2 79 59 24 d0    	vpbroadcastq xmm4,QWORD PTR [r8+rdx*8]
   5076d:	c4 c2 79 59 2c c8    	vpbroadcastq xmm5,QWORD PTR [r8+rcx*8]
   50773:	c4 e3 55 38 e4 01    	vinserti128 ymm4,ymm5,xmm4,0x1
   50779:	c4 e3 7d 02 e4 cc    	vpblendd ymm4,ymm0,ymm4,0xcc
   5077f:	c5 dd fc db          	vpaddb ymm3,ymm4,ymm3
   50783:	48 89 5d 88          	mov    QWORD PTR [rbp-0x78],rbx
   50787:	49 29 dd             	sub    r13,rbx
   5078a:	4b 8d 0c 29          	lea    rcx,[r9+r13*1]
   5078e:	4c 89 ea             	mov    rdx,r13
   50791:	48 29 fa             	sub    rdx,rdi
   50794:	4c 01 ca             	add    rdx,r9
   50797:	c4 c1 7a 6f 64 0f 20 	vmovdqu xmm4,XMMWORD PTR [r15+rcx*1+0x20]
   5079e:	c4 c3 5d 38 64 17 30 	vinserti128 ymm4,ymm4,XMMWORD PTR [r15+rdx*1+0x30],0x1
   507a5:	01 
   507a6:	49 8d 0c 32          	lea    rcx,[r10+rsi*1]
   507aa:	c4 c1 7a 6f 2c 32    	vmovdqu xmm5,XMMWORD PTR [r10+rsi*1]
   507b0:	c4 e3 55 38 2c 0f 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [rdi+rcx*1],0x1
   507b7:	c4 e2 55 00 eb       	vpshufb ymm5,ymm5,ymm3
   507bc:	c5 e5 ef d9          	vpxor  ymm3,ymm3,ymm1
   507c0:	c4 e2 5d 00 db       	vpshufb ymm3,ymm4,ymm3
   507c5:	c5 e5 eb dd          	vpor   ymm3,ymm3,ymm5
   507c9:	48 01 c6             	add    rsi,rax
   507cc:	43 8b 4c 23 08       	mov    ecx,DWORD PTR [r11+r12*1+0x8]
   507d1:	0f b7 d1             	movzx  edx,cx
   507d4:	f3 0f b8 d2          	popcnt edx,edx
   507d8:	f3 0f b8 d9          	popcnt ebx,ecx
   507dc:	0f b6 f9             	movzx  edi,cl
   507df:	c1 e7 04             	shl    edi,0x4
   507e2:	41 89 c8             	mov    r8d,ecx
   507e5:	41 c1 e8 0c          	shr    r8d,0xc
   507e9:	41 81 e0 f0 0f 00 00 	and    r8d,0xff0
   507f0:	c4 a1 79 6f 24 37    	vmovdqa xmm4,XMMWORD PTR [rdi+r14*1]
   507f6:	c4 83 5d 38 24 30 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [r8+r14*1],0x1
   507fd:	0f b6 fd             	movzx  edi,ch
   50800:	c1 e9 18             	shr    ecx,0x18
   50803:	4c 8d 05 76 d1 fc ff 	lea    r8,[rip+0xfffffffffffcd176]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   5080a:	c4 c2 79 59 2c c8    	vpbroadcastq xmm5,QWORD PTR [r8+rcx*8]
   50810:	c4 c2 79 59 34 f8    	vpbroadcastq xmm6,QWORD PTR [r8+rdi*8]
   50816:	c4 e3 4d 38 ed 01    	vinserti128 ymm5,ymm6,xmm5,0x1
   5081c:	c4 e3 7d 02 ed cc    	vpblendd ymm5,ymm0,ymm5,0xcc
   50822:	c5 d5 fc e4          	vpaddb ymm4,ymm5,ymm4
   50826:	48 89 45 90          	mov    QWORD PTR [rbp-0x70],rax
   5082a:	49 29 c5             	sub    r13,rax
   5082d:	4b 8d 0c 29          	lea    rcx,[r9+r13*1]
   50831:	4c 89 ef             	mov    rdi,r13
   50834:	48 29 d7             	sub    rdi,rdx
   50837:	4c 01 cf             	add    rdi,r9
   5083a:	c4 c1 7a 6f 6c 0f 40 	vmovdqu xmm5,XMMWORD PTR [r15+rcx*1+0x40]
   50841:	c4 c3 55 38 6c 3f 50 	vinserti128 ymm5,ymm5,XMMWORD PTR [r15+rdi*1+0x50],0x1
   50848:	01 
   50849:	49 8d 0c 32          	lea    rcx,[r10+rsi*1]
   5084d:	c4 c1 7a 6f 34 32    	vmovdqu xmm6,XMMWORD PTR [r10+rsi*1]
   50853:	c4 e3 4d 38 34 0a 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [rdx+rcx*1],0x1
   5085a:	c4 e2 4d 00 f4       	vpshufb ymm6,ymm6,ymm4
   5085f:	c5 dd ef e1          	vpxor  ymm4,ymm4,ymm1
   50863:	c4 e2 55 00 e4       	vpshufb ymm4,ymm5,ymm4
   50868:	c5 dd eb e6          	vpor   ymm4,ymm4,ymm6
   5086c:	48 01 de             	add    rsi,rbx
   5086f:	43 8b 4c 23 0c       	mov    ecx,DWORD PTR [r11+r12*1+0xc]
   50874:	4d 89 de             	mov    r14,r11
   50877:	0f b7 d1             	movzx  edx,cx
   5087a:	f3 0f b8 d2          	popcnt edx,edx
   5087e:	f3 0f b8 c1          	popcnt eax,ecx
   50882:	0f b6 f9             	movzx  edi,cl
   50885:	c1 e7 04             	shl    edi,0x4
   50888:	41 89 c8             	mov    r8d,ecx
   5088b:	41 c1 e8 0c          	shr    r8d,0xc
   5088f:	41 81 e0 f0 0f 00 00 	and    r8d,0xff0
   50896:	4c 8d 1d e3 c0 fc ff 	lea    r11,[rip+0xfffffffffffcc0e3]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   5089d:	c4 a1 79 6f 2c 1f    	vmovdqa xmm5,XMMWORD PTR [rdi+r11*1]
   508a3:	c4 83 55 38 2c 18 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [r8+r11*1],0x1
   508aa:	0f b6 fd             	movzx  edi,ch
   508ad:	c1 e9 18             	shr    ecx,0x18
   508b0:	4c 8d 05 c9 d0 fc ff 	lea    r8,[rip+0xfffffffffffcd0c9]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   508b7:	c4 c2 79 59 34 c8    	vpbroadcastq xmm6,QWORD PTR [r8+rcx*8]
   508bd:	c4 c2 79 59 3c f8    	vpbroadcastq xmm7,QWORD PTR [r8+rdi*8]
   508c3:	c4 e3 45 38 f6 01    	vinserti128 ymm6,ymm7,xmm6,0x1
   508c9:	c4 e3 7d 02 f6 cc    	vpblendd ymm6,ymm0,ymm6,0xcc
   508cf:	c5 cd fc ed          	vpaddb ymm5,ymm6,ymm5
   508d3:	48 89 5d 98          	mov    QWORD PTR [rbp-0x68],rbx
   508d7:	49 29 dd             	sub    r13,rbx
   508da:	4b 8d 0c 29          	lea    rcx,[r9+r13*1]
   508de:	4c 89 ef             	mov    rdi,r13
   508e1:	48 29 d7             	sub    rdi,rdx
   508e4:	4c 01 cf             	add    rdi,r9
   508e7:	c4 c1 7a 6f 74 0f 60 	vmovdqu xmm6,XMMWORD PTR [r15+rcx*1+0x60]
   508ee:	c4 c3 4d 38 74 3f 70 	vinserti128 ymm6,ymm6,XMMWORD PTR [r15+rdi*1+0x70],0x1
   508f5:	01 
   508f6:	49 8d 0c 32          	lea    rcx,[r10+rsi*1]
   508fa:	c4 c1 7a 6f 3c 32    	vmovdqu xmm7,XMMWORD PTR [r10+rsi*1]
   50900:	c4 e3 45 38 3c 0a 01 	vinserti128 ymm7,ymm7,XMMWORD PTR [rdx+rcx*1],0x1
   50907:	c4 e2 45 00 fd       	vpshufb ymm7,ymm7,ymm5
   5090c:	c5 d5 ef e9          	vpxor  ymm5,ymm5,ymm1
   50910:	c4 e2 4d 00 ed       	vpshufb ymm5,ymm6,ymm5
   50915:	c5 d5 eb ef          	vpor   ymm5,ymm5,ymm7
   50919:	48 01 c6             	add    rsi,rax
   5091c:	43 8b 4c 26 10       	mov    ecx,DWORD PTR [r14+r12*1+0x10]
   50921:	0f b7 d1             	movzx  edx,cx
   50924:	f3 0f b8 d2          	popcnt edx,edx
   50928:	45 31 db             	xor    r11d,r11d
   5092b:	f3 44 0f b8 d9       	popcnt r11d,ecx
   50930:	0f b6 f9             	movzx  edi,cl
   50933:	c1 e7 04             	shl    edi,0x4
   50936:	89 cb                	mov    ebx,ecx
   50938:	c1 eb 0c             	shr    ebx,0xc
   5093b:	81 e3 f0 0f 00 00    	and    ebx,0xff0
   50941:	4c 8d 05 38 c0 fc ff 	lea    r8,[rip+0xfffffffffffcc038]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50948:	c4 a1 79 6f 34 07    	vmovdqa xmm6,XMMWORD PTR [rdi+r8*1]
   5094e:	c4 a3 4d 38 34 03 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [rbx+r8*1],0x1
   50955:	0f b6 fd             	movzx  edi,ch
   50958:	c1 e9 18             	shr    ecx,0x18
   5095b:	4c 8d 05 1e d0 fc ff 	lea    r8,[rip+0xfffffffffffcd01e]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50962:	c4 c2 79 59 3c c8    	vpbroadcastq xmm7,QWORD PTR [r8+rcx*8]
   50968:	c4 42 79 59 04 f8    	vpbroadcastq xmm8,QWORD PTR [r8+rdi*8]
   5096e:	c4 e3 3d 38 ff 01    	vinserti128 ymm7,ymm8,xmm7,0x1
   50974:	c4 e3 7d 02 ff cc    	vpblendd ymm7,ymm0,ymm7,0xcc
   5097a:	c5 c5 fc f6          	vpaddb ymm6,ymm7,ymm6
   5097e:	48 89 45 a0          	mov    QWORD PTR [rbp-0x60],rax
   50982:	49 29 c5             	sub    r13,rax
   50985:	4b 8d 0c 29          	lea    rcx,[r9+r13*1]
   50989:	4c 89 ef             	mov    rdi,r13
   5098c:	48 29 d7             	sub    rdi,rdx
   5098f:	4c 01 cf             	add    rdi,r9
   50992:	c4 c1 7a 6f bc 0f 80 	vmovdqu xmm7,XMMWORD PTR [r15+rcx*1+0x80]
   50999:	00 00 00 
   5099c:	c4 c3 45 38 bc 3f 90 	vinserti128 ymm7,ymm7,XMMWORD PTR [r15+rdi*1+0x90],0x1
   509a3:	00 00 00 01 
   509a7:	49 8d 0c 32          	lea    rcx,[r10+rsi*1]
   509ab:	c4 41 7a 6f 04 32    	vmovdqu xmm8,XMMWORD PTR [r10+rsi*1]
   509b1:	c4 63 3d 38 04 0a 01 	vinserti128 ymm8,ymm8,XMMWORD PTR [rdx+rcx*1],0x1
   509b8:	c4 62 3d 00 c6       	vpshufb ymm8,ymm8,ymm6
   509bd:	c5 cd ef f1          	vpxor  ymm6,ymm6,ymm1
   509c1:	c4 e2 45 00 f6       	vpshufb ymm6,ymm7,ymm6
   509c6:	c5 bd eb f6          	vpor   ymm6,ymm8,ymm6
   509ca:	4c 01 de             	add    rsi,r11
   509cd:	4c 89 f0             	mov    rax,r14
   509d0:	43 8b 4c 26 14       	mov    ecx,DWORD PTR [r14+r12*1+0x14]
   509d5:	0f b7 d1             	movzx  edx,cx
   509d8:	f3 0f b8 d2          	popcnt edx,edx
   509dc:	31 db                	xor    ebx,ebx
   509de:	f3 0f b8 d9          	popcnt ebx,ecx
   509e2:	0f b6 f9             	movzx  edi,cl
   509e5:	c1 e7 04             	shl    edi,0x4
   509e8:	4c 8d 35 91 bf fc ff 	lea    r14,[rip+0xfffffffffffcbf91]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   509ef:	c4 a1 79 6f 3c 37    	vmovdqa xmm7,XMMWORD PTR [rdi+r14*1]
   509f5:	89 cf                	mov    edi,ecx
   509f7:	c1 ef 0c             	shr    edi,0xc
   509fa:	81 e7 f0 0f 00 00    	and    edi,0xff0
   50a00:	c4 a3 45 38 3c 37 01 	vinserti128 ymm7,ymm7,XMMWORD PTR [rdi+r14*1],0x1
   50a07:	0f b6 fd             	movzx  edi,ch
   50a0a:	c1 e9 18             	shr    ecx,0x18
   50a0d:	c4 42 79 59 04 c8    	vpbroadcastq xmm8,QWORD PTR [r8+rcx*8]
   50a13:	c4 42 79 59 0c f8    	vpbroadcastq xmm9,QWORD PTR [r8+rdi*8]
   50a19:	c4 43 35 38 c0 01    	vinserti128 ymm8,ymm9,xmm8,0x1
   50a1f:	c4 43 7d 02 c0 cc    	vpblendd ymm8,ymm0,ymm8,0xcc
   50a25:	c5 bd fc ff          	vpaddb ymm7,ymm8,ymm7
   50a29:	4c 89 5d a8          	mov    QWORD PTR [rbp-0x58],r11
   50a2d:	4d 29 dd             	sub    r13,r11
   50a30:	4b 8d 0c 29          	lea    rcx,[r9+r13*1]
   50a34:	4c 89 ef             	mov    rdi,r13
   50a37:	48 29 d7             	sub    rdi,rdx
   50a3a:	4c 01 cf             	add    rdi,r9
   50a3d:	c4 41 7a 6f 84 0f a0 	vmovdqu xmm8,XMMWORD PTR [r15+rcx*1+0xa0]
   50a44:	00 00 00 
   50a47:	c4 43 3d 38 84 3f b0 	vinserti128 ymm8,ymm8,XMMWORD PTR [r15+rdi*1+0xb0],0x1
   50a4e:	00 00 00 01 
   50a52:	49 8d 0c 32          	lea    rcx,[r10+rsi*1]
   50a56:	c4 41 7a 6f 0c 32    	vmovdqu xmm9,XMMWORD PTR [r10+rsi*1]
   50a5c:	c4 63 35 38 0c 0a 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [rdx+rcx*1],0x1
   50a63:	c4 62 35 00 cf       	vpshufb ymm9,ymm9,ymm7
   50a68:	c5 c5 ef f9          	vpxor  ymm7,ymm7,ymm1
   50a6c:	c4 e2 3d 00 ff       	vpshufb ymm7,ymm8,ymm7
   50a71:	c5 b5 eb ff          	vpor   ymm7,ymm9,ymm7
   50a75:	48 01 de             	add    rsi,rbx
   50a78:	42 8b 4c 20 18       	mov    ecx,DWORD PTR [rax+r12*1+0x18]
   50a7d:	49 89 c3             	mov    r11,rax
   50a80:	0f b7 d1             	movzx  edx,cx
   50a83:	31 ff                	xor    edi,edi
   50a85:	f3 0f b8 fa          	popcnt edi,edx
   50a89:	0f b6 d1             	movzx  edx,cl
   50a8c:	c1 e2 04             	shl    edx,0x4
   50a8f:	c4 21 79 6f 04 32    	vmovdqa xmm8,XMMWORD PTR [rdx+r14*1]
   50a95:	89 ca                	mov    edx,ecx
   50a97:	c1 ea 0c             	shr    edx,0xc
   50a9a:	81 e2 f0 0f 00 00    	and    edx,0xff0
   50aa0:	c4 23 3d 38 04 32 01 	vinserti128 ymm8,ymm8,XMMWORD PTR [rdx+r14*1],0x1
   50aa7:	31 d2                	xor    edx,edx
   50aa9:	f3 0f b8 d1          	popcnt edx,ecx
   50aad:	0f b6 c5             	movzx  eax,ch
   50ab0:	c1 e9 18             	shr    ecx,0x18
   50ab3:	c4 42 79 59 0c c8    	vpbroadcastq xmm9,QWORD PTR [r8+rcx*8]
   50ab9:	c4 42 79 59 14 c0    	vpbroadcastq xmm10,QWORD PTR [r8+rax*8]
   50abf:	c4 43 2d 38 c9 01    	vinserti128 ymm9,ymm10,xmm9,0x1
   50ac5:	c4 43 7d 02 c9 cc    	vpblendd ymm9,ymm0,ymm9,0xcc
   50acb:	c4 41 35 fc c0       	vpaddb ymm8,ymm9,ymm8
   50ad0:	49 29 dd             	sub    r13,rbx
   50ad3:	4b 8d 04 29          	lea    rax,[r9+r13*1]
   50ad7:	c4 41 7a 6f 8c 07 c0 	vmovdqu xmm9,XMMWORD PTR [r15+rax*1+0xc0]
   50ade:	00 00 00 
   50ae1:	4c 89 e8             	mov    rax,r13
   50ae4:	48 29 f8             	sub    rax,rdi
   50ae7:	4c 01 c8             	add    rax,r9
   50aea:	c4 43 35 38 8c 07 d0 	vinserti128 ymm9,ymm9,XMMWORD PTR [r15+rax*1+0xd0],0x1
   50af1:	00 00 00 01 
   50af5:	49 8d 04 32          	lea    rax,[r10+rsi*1]
   50af9:	c4 41 7a 6f 14 32    	vmovdqu xmm10,XMMWORD PTR [r10+rsi*1]
   50aff:	c4 63 2d 38 14 07 01 	vinserti128 ymm10,ymm10,XMMWORD PTR [rdi+rax*1],0x1
   50b06:	c4 42 2d 00 d0       	vpshufb ymm10,ymm10,ymm8
   50b0b:	c5 3d ef c1          	vpxor  ymm8,ymm8,ymm1
   50b0f:	c4 42 35 00 c0       	vpshufb ymm8,ymm9,ymm8
   50b14:	c4 41 3d eb c2       	vpor   ymm8,ymm8,ymm10
   50b19:	48 01 d6             	add    rsi,rdx
   50b1c:	43 8b 4c 23 1c       	mov    ecx,DWORD PTR [r11+r12*1+0x1c]
   50b21:	0f b7 c1             	movzx  eax,cx
   50b24:	0f b6 f9             	movzx  edi,cl
   50b27:	c1 e7 04             	shl    edi,0x4
   50b2a:	c4 21 79 6f 0c 37    	vmovdqa xmm9,XMMWORD PTR [rdi+r14*1]
   50b30:	89 cf                	mov    edi,ecx
   50b32:	c1 ef 0c             	shr    edi,0xc
   50b35:	81 e7 f0 0f 00 00    	and    edi,0xff0
   50b3b:	c4 23 35 38 0c 37 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [rdi+r14*1],0x1
   50b42:	31 ff                	xor    edi,edi
   50b44:	f3 0f b8 f8          	popcnt edi,eax
   50b48:	f3 44 0f b8 e1       	popcnt r12d,ecx
   50b4d:	0f b6 c5             	movzx  eax,ch
   50b50:	c1 e9 18             	shr    ecx,0x18
   50b53:	c4 42 79 59 14 c8    	vpbroadcastq xmm10,QWORD PTR [r8+rcx*8]
   50b59:	c4 42 79 59 1c c0    	vpbroadcastq xmm11,QWORD PTR [r8+rax*8]
   50b5f:	c4 43 25 38 d2 01    	vinserti128 ymm10,ymm11,xmm10,0x1
   50b65:	c4 43 7d 02 d2 cc    	vpblendd ymm10,ymm0,ymm10,0xcc
   50b6b:	c4 41 2d fc c9       	vpaddb ymm9,ymm10,ymm9
   50b70:	49 29 d5             	sub    r13,rdx
   50b73:	4b 8d 04 29          	lea    rax,[r9+r13*1]
   50b77:	c4 41 7a 6f 94 07 e0 	vmovdqu xmm10,XMMWORD PTR [r15+rax*1+0xe0]
   50b7e:	00 00 00 
   50b81:	4c 89 e8             	mov    rax,r13
   50b84:	48 29 f8             	sub    rax,rdi
   50b87:	4c 01 c8             	add    rax,r9
   50b8a:	4d 89 d1             	mov    r9,r10
   50b8d:	c4 43 2d 38 94 07 f0 	vinserti128 ymm10,ymm10,XMMWORD PTR [r15+rax*1+0xf0],0x1
   50b94:	00 00 00 01 
   50b98:	49 8d 04 32          	lea    rax,[r10+rsi*1]
   50b9c:	c4 41 7a 6f 1c 32    	vmovdqu xmm11,XMMWORD PTR [r10+rsi*1]
   50ba2:	c4 63 25 38 1c 07 01 	vinserti128 ymm11,ymm11,XMMWORD PTR [rdi+rax*1],0x1
   50ba9:	c4 42 25 00 d9       	vpshufb ymm11,ymm11,ymm9
   50bae:	c5 35 ef c9          	vpxor  ymm9,ymm9,ymm1
   50bb2:	c4 42 2d 00 c9       	vpshufb ymm9,ymm10,ymm9
   50bb7:	c4 41 35 eb cb       	vpor   ymm9,ymm9,ymm11
   50bbc:	48 8b 45 18          	mov    rax,QWORD PTR [rbp+0x18]
   50bc0:	c4 a1 7e 7f 14 38    	vmovdqu YMMWORD PTR [rax+r15*1],ymm2
   50bc6:	c4 a1 7e 7f 5c 38 20 	vmovdqu YMMWORD PTR [rax+r15*1+0x20],ymm3
   50bcd:	c4 a1 7e 7f 64 38 40 	vmovdqu YMMWORD PTR [rax+r15*1+0x40],ymm4
   50bd4:	c4 a1 7e 7f 6c 38 60 	vmovdqu YMMWORD PTR [rax+r15*1+0x60],ymm5
   50bdb:	c4 a1 7e 7f b4 38 80 	vmovdqu YMMWORD PTR [rax+r15*1+0x80],ymm6
   50be2:	00 00 00 
   50be5:	c4 a1 7e 7f bc 38 a0 	vmovdqu YMMWORD PTR [rax+r15*1+0xa0],ymm7
   50bec:	00 00 00 
   50bef:	c4 21 7e 7f 84 38 c0 	vmovdqu YMMWORD PTR [rax+r15*1+0xc0],ymm8
   50bf6:	00 00 00 
   50bf9:	c4 21 7e 7f 8c 38 e0 	vmovdqu YMMWORD PTR [rax+r15*1+0xe0],ymm9
   50c00:	00 00 00 
   50c03:	4e 8d 1c 26          	lea    r11,[rsi+r12*1]
   50c07:	49 8d 87 00 02 00 00 	lea    rax,[r15+0x200]
   50c0e:	49 8d bf 00 01 00 00 	lea    rdi,[r15+0x100]
   50c15:	48 3b 45 b8          	cmp    rax,QWORD PTR [rbp-0x48]
   50c19:	77 2a                	ja     50c45 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x665>
   50c1b:	4d 29 e5             	sub    r13,r12
   50c1e:	4b 8d 04 2f          	lea    rax,[r15+r13*1]
   50c22:	48 05 00 02 00 00    	add    rax,0x200
   50c28:	48 3b 45 d0          	cmp    rax,QWORD PTR [rbp-0x30]
   50c2c:	77 17                	ja     50c45 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x665>
   50c2e:	49 8d 04 34          	lea    rax,[r12+rsi*1]
   50c32:	48 05 00 01 00 00    	add    rax,0x100
   50c38:	49 89 ff             	mov    r15,rdi
   50c3b:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50c3f:	0f 86 1b fa ff ff    	jbe    50660 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x80>
   50c45:	8b 4d 88             	mov    ecx,DWORD PTR [rbp-0x78]
   50c48:	48 8b 45 80          	mov    rax,QWORD PTR [rbp-0x80]
   50c4c:	48 01 c8             	add    rax,rcx
   50c4f:	8b 4d 90             	mov    ecx,DWORD PTR [rbp-0x70]
   50c52:	8b 75 98             	mov    esi,DWORD PTR [rbp-0x68]
   50c55:	48 01 ce             	add    rsi,rcx
   50c58:	48 01 c6             	add    rsi,rax
   50c5b:	8b 45 a0             	mov    eax,DWORD PTR [rbp-0x60]
   50c5e:	8b 4d a8             	mov    ecx,DWORD PTR [rbp-0x58]
   50c61:	48 01 c1             	add    rcx,rax
   50c64:	89 d8                	mov    eax,ebx
   50c66:	48 01 c8             	add    rax,rcx
   50c69:	48 01 f0             	add    rax,rsi
   50c6c:	89 d1                	mov    ecx,edx
   50c6e:	44 89 e2             	mov    edx,r12d
   50c71:	48 01 ca             	add    rdx,rcx
   50c74:	48 01 c2             	add    rdx,rax
   50c77:	48 89 f8             	mov    rax,rdi
   50c7a:	48 29 d0             	sub    rax,rdx
   50c7d:	48 8b 75 b0          	mov    rsi,QWORD PTR [rbp-0x50]
   50c81:	48 8b 55 b8          	mov    rdx,QWORD PTR [rbp-0x48]
   50c85:	48 8d 4f 20          	lea    rcx,[rdi+0x20]
   50c89:	48 39 d1             	cmp    rcx,rdx
   50c8c:	0f 86 ed 00 00 00    	jbe    50d7f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x79f>
   50c92:	49 89 fc             	mov    r12,rdi
   50c95:	49 89 c5             	mov    r13,rax
   50c98:	49 8d 44 24 10       	lea    rax,[r12+0x10]
   50c9d:	48 39 d0             	cmp    rax,rdx
   50ca0:	0f 87 ef 01 00 00    	ja     50e95 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8b5>
   50ca6:	49 8d 45 10          	lea    rax,[r13+0x10]
   50caa:	48 3b 45 d0          	cmp    rax,QWORD PTR [rbp-0x30]
   50cae:	4c 8b 7d c0          	mov    r15,QWORD PTR [rbp-0x40]
   50cb2:	0f 87 d8 01 00 00    	ja     50e90 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8b0>
   50cb8:	49 8d 43 10          	lea    rax,[r11+0x10]
   50cbc:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50cc0:	0f 87 ca 01 00 00    	ja     50e90 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8b0>
   50cc6:	48 8d 0d b3 bc fc ff 	lea    rcx,[rip+0xfffffffffffcbcb3]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50ccd:	48 8d 3d ac cc fc ff 	lea    rdi,[rip+0xfffffffffffcccac]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50cd4:	c5 f9 76 c0          	vpcmpeqd xmm0,xmm0,xmm0
   50cd8:	0f 1f 84 00 00 00 00 	nop    DWORD PTR [rax+rax*1+0x0]
   50cdf:	00 
   50ce0:	4c 89 e0             	mov    rax,r12
   50ce3:	48 c1 e8 03          	shr    rax,0x3
   50ce7:	41 0f b7 04 07       	movzx  eax,WORD PTR [r15+rax*1]
   50cec:	0f b6 d8             	movzx  ebx,al
   50cef:	4c 8b 45 c8          	mov    r8,QWORD PTR [rbp-0x38]
   50cf3:	c4 81 7a 6f 0c 28    	vmovdqu xmm1,XMMWORD PTR [r8+r13*1]
   50cf9:	c4 81 7a 6f 14 19    	vmovdqu xmm2,XMMWORD PTR [r9+r11*1]
   50cff:	c1 e3 04             	shl    ebx,0x4
   50d02:	45 31 c0             	xor    r8d,r8d
   50d05:	f3 44 0f b8 c0       	popcnt r8d,eax
   50d0a:	c1 e8 08             	shr    eax,0x8
   50d0d:	c5 fa 7e 1c c7       	vmovq  xmm3,QWORD PTR [rdi+rax*8]
   50d12:	c5 e1 73 fb 08       	vpslldq xmm3,xmm3,0x8
   50d17:	c5 e1 fc 1c 0b       	vpaddb xmm3,xmm3,XMMWORD PTR [rbx+rcx*1]
   50d1c:	c4 e2 69 00 d3       	vpshufb xmm2,xmm2,xmm3
   50d21:	c5 e1 ef d8          	vpxor  xmm3,xmm3,xmm0
   50d25:	c4 e2 71 00 cb       	vpshufb xmm1,xmm1,xmm3
   50d2a:	c5 f1 eb ca          	vpor   xmm1,xmm1,xmm2
   50d2e:	48 8b 45 18          	mov    rax,QWORD PTR [rbp+0x18]
   50d32:	c4 a1 7a 7f 0c 20    	vmovdqu XMMWORD PTR [rax+r12*1],xmm1
   50d38:	4b 8d 04 18          	lea    rax,[r8+r11*1]
   50d3c:	4c 89 eb             	mov    rbx,r13
   50d3f:	4c 29 c3             	sub    rbx,r8
   50d42:	4c 8d 6b 10          	lea    r13,[rbx+0x10]
   50d46:	4d 8d 74 24 20       	lea    r14,[r12+0x20]
   50d4b:	49 83 c4 10          	add    r12,0x10
   50d4f:	49 39 d6             	cmp    r14,rdx
   50d52:	0f 87 44 01 00 00    	ja     50e9c <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8bc>
   50d58:	48 83 c3 20          	add    rbx,0x20
   50d5c:	48 3b 5d d0          	cmp    rbx,QWORD PTR [rbp-0x30]
   50d60:	0f 87 36 01 00 00    	ja     50e9c <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8bc>
   50d66:	4d 01 d8             	add    r8,r11
   50d69:	49 83 c0 10          	add    r8,0x10
   50d6d:	49 89 c3             	mov    r11,rax
   50d70:	4c 3b 45 10          	cmp    r8,QWORD PTR [rbp+0x10]
   50d74:	0f 86 66 ff ff ff    	jbe    50ce0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x700>
   50d7a:	e9 1d 01 00 00       	jmp    50e9c <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8bc>
   50d7f:	4c 8d 3d fa bb fc ff 	lea    r15,[rip+0xfffffffffffcbbfa]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50d86:	4c 8d 05 f3 cb fc ff 	lea    r8,[rip+0xfffffffffffccbf3]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50d8d:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   50d91:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   50d95:	66 66 2e 0f 1f 84 00 	data16 cs nop WORD PTR [rax+rax*1+0x0]
   50d9c:	00 00 00 00 
   50da0:	48 89 f9             	mov    rcx,rdi
   50da3:	48 c1 e9 03          	shr    rcx,0x3
   50da7:	48 8b 5d c0          	mov    rbx,QWORD PTR [rbp-0x40]
   50dab:	8b 1c 0b             	mov    ebx,DWORD PTR [rbx+rcx*1]
   50dae:	0f b7 cb             	movzx  ecx,bx
   50db1:	45 31 e4             	xor    r12d,r12d
   50db4:	f3 44 0f b8 e1       	popcnt r12d,ecx
   50db9:	4c 8d 68 20          	lea    r13,[rax+0x20]
   50dbd:	4d 89 ee             	mov    r14,r13
   50dc0:	4d 29 e6             	sub    r14,r12
   50dc3:	4c 3b 75 d0          	cmp    r14,QWORD PTR [rbp-0x30]
   50dc7:	0f 87 c5 fe ff ff    	ja     50c92 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6b2>
   50dcd:	4f 8d 34 23          	lea    r14,[r11+r12*1]
   50dd1:	49 83 c6 10          	add    r14,0x10
   50dd5:	4c 3b 75 10          	cmp    r14,QWORD PTR [rbp+0x10]
   50dd9:	0f 87 b3 fe ff ff    	ja     50c92 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6b2>
   50ddf:	44 0f b6 f3          	movzx  r14d,bl
   50de3:	41 c1 e6 04          	shl    r14d,0x4
   50de7:	c4 81 79 6f 14 3e    	vmovdqa xmm2,XMMWORD PTR [r14+r15*1]
   50ded:	41 89 de             	mov    r14d,ebx
   50df0:	41 c1 ee 0c          	shr    r14d,0xc
   50df4:	41 81 e6 f0 0f 00 00 	and    r14d,0xff0
   50dfb:	c4 83 6d 38 14 3e 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [r14+r15*1],0x1
   50e02:	41 89 de             	mov    r14d,ebx
   50e05:	41 c1 ee 18          	shr    r14d,0x18
   50e09:	c4 82 79 59 1c f0    	vpbroadcastq xmm3,QWORD PTR [r8+r14*8]
   50e0f:	4f 8d 34 23          	lea    r14,[r11+r12*1]
   50e13:	c4 81 7a 6f 24 19    	vmovdqu xmm4,XMMWORD PTR [r9+r11*1]
   50e19:	c4 83 5d 38 24 31 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [r9+r14*1],0x1
   50e20:	0f b6 cf             	movzx  ecx,bh
   50e23:	c4 c2 79 59 2c c8    	vpbroadcastq xmm5,QWORD PTR [r8+rcx*8]
   50e29:	48 8b 4d c8          	mov    rcx,QWORD PTR [rbp-0x38]
   50e2d:	c5 fa 6f 34 01       	vmovdqu xmm6,XMMWORD PTR [rcx+rax*1]
   50e32:	4c 29 e0             	sub    rax,r12
   50e35:	c4 e3 55 38 db 01    	vinserti128 ymm3,ymm5,xmm3,0x1
   50e3b:	c4 e3 7d 02 db cc    	vpblendd ymm3,ymm0,ymm3,0xcc
   50e41:	c5 e5 fc d2          	vpaddb ymm2,ymm3,ymm2
   50e45:	c4 e3 4d 38 5c 01 10 	vinserti128 ymm3,ymm6,XMMWORD PTR [rcx+rax*1+0x10],0x1
   50e4c:	01 
   50e4d:	c4 e2 5d 00 e2       	vpshufb ymm4,ymm4,ymm2
   50e52:	c5 ed ef d1          	vpxor  ymm2,ymm2,ymm1
   50e56:	c4 e2 65 00 d2       	vpshufb ymm2,ymm3,ymm2
   50e5b:	c5 ed eb d4          	vpor   ymm2,ymm2,ymm4
   50e5f:	48 8b 45 18          	mov    rax,QWORD PTR [rbp+0x18]
   50e63:	c5 fe 7f 14 38       	vmovdqu YMMWORD PTR [rax+rdi*1],ymm2
   50e68:	31 c0                	xor    eax,eax
   50e6a:	f3 0f b8 c3          	popcnt eax,ebx
   50e6e:	49 01 c3             	add    r11,rax
   50e71:	49 29 c5             	sub    r13,rax
   50e74:	4c 8d 67 20          	lea    r12,[rdi+0x20]
   50e78:	48 83 c7 40          	add    rdi,0x40
   50e7c:	4c 89 e8             	mov    rax,r13
   50e7f:	48 39 d7             	cmp    rdi,rdx
   50e82:	4c 89 e7             	mov    rdi,r12
   50e85:	0f 86 15 ff ff ff    	jbe    50da0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7c0>
   50e8b:	e9 08 fe ff ff       	jmp    50c98 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6b8>
   50e90:	4c 89 d8             	mov    rax,r11
   50e93:	eb 07                	jmp    50e9c <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8bc>
   50e95:	4c 89 d8             	mov    rax,r11
   50e98:	4c 8b 7d c0          	mov    r15,QWORD PTR [rbp-0x40]
   50e9c:	48 89 d1             	mov    rcx,rdx
   50e9f:	4c 29 e1             	sub    rcx,r12
   50ea2:	48 8d 3c 08          	lea    rdi,[rax+rcx*1]
   50ea6:	48 3b 7d 10          	cmp    rdi,QWORD PTR [rbp+0x10]
   50eaa:	77 6b                	ja     50f17 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x937>
   50eac:	4c 01 e9             	add    rcx,r13
   50eaf:	48 3b 4d d0          	cmp    rcx,QWORD PTR [rbp-0x30]
   50eb3:	77 62                	ja     50f17 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x937>
   50eb5:	4c 39 e2             	cmp    rdx,r12
   50eb8:	0f 86 c8 00 00 00    	jbe    50f86 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x9a6>
   50ebe:	66 90                	xchg   ax,ax
   50ec0:	4d 89 e0             	mov    r8,r12
   50ec3:	49 c1 e8 03          	shr    r8,0x3
   50ec7:	49 39 f0             	cmp    r8,rsi
   50eca:	0f 83 db 00 00 00    	jae    50fab <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x9cb>
   50ed0:	44 89 e1             	mov    ecx,r12d
   50ed3:	80 e1 07             	and    cl,0x7
   50ed6:	40 b7 01             	mov    dil,0x1
   50ed9:	40 d2 e7             	shl    dil,cl
   50edc:	31 c9                	xor    ecx,ecx
   50ede:	45 31 db             	xor    r11d,r11d
   50ee1:	43 84 3c 07          	test   BYTE PTR [r15+r8*1],dil
   50ee5:	48 8b 7d c8          	mov    rdi,QWORD PTR [rbp-0x38]
   50ee9:	4a 8d 3c 2f          	lea    rdi,[rdi+r13*1]
   50eed:	4d 8d 04 01          	lea    r8,[r9+rax*1]
   50ef1:	49 0f 45 f8          	cmovne rdi,r8
   50ef5:	0f 94 c1             	sete   cl
   50ef8:	41 0f 95 c3          	setne  r11b
   50efc:	4c 01 d8             	add    rax,r11
   50eff:	49 01 cd             	add    r13,rcx
   50f02:	0f b6 0f             	movzx  ecx,BYTE PTR [rdi]
   50f05:	48 8b 7d 18          	mov    rdi,QWORD PTR [rbp+0x18]
   50f09:	42 88 0c 27          	mov    BYTE PTR [rdi+r12*1],cl
   50f0d:	49 ff c4             	inc    r12
   50f10:	4c 39 e2             	cmp    rdx,r12
   50f13:	75 ab                	jne    50ec0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8e0>
   50f15:	eb 6f                	jmp    50f86 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x9a6>
   50f17:	4c 39 e2             	cmp    rdx,r12
   50f1a:	77 1c                	ja     50f38 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x958>
   50f1c:	eb 68                	jmp    50f86 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x9a6>
   50f1e:	66 90                	xchg   ax,ax
   50f20:	41 0f b6 0c 01       	movzx  ecx,BYTE PTR [r9+rax*1]
   50f25:	48 8b 7d 18          	mov    rdi,QWORD PTR [rbp+0x18]
   50f29:	42 88 0c 27          	mov    BYTE PTR [rdi+r12*1],cl
   50f2d:	48 ff c0             	inc    rax
   50f30:	49 ff c4             	inc    r12
   50f33:	4c 39 e2             	cmp    rdx,r12
   50f36:	74 4e                	je     50f86 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x9a6>
   50f38:	4c 89 e1             	mov    rcx,r12
   50f3b:	48 c1 e9 03          	shr    rcx,0x3
   50f3f:	48 39 f1             	cmp    rcx,rsi
   50f42:	73 54                	jae    50f98 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x9b8>
   50f44:	41 0f b6 0c 0f       	movzx  ecx,BYTE PTR [r15+rcx*1]
   50f49:	44 89 e7             	mov    edi,r12d
   50f4c:	83 e7 07             	and    edi,0x7
   50f4f:	0f a3 f9             	bt     ecx,edi
   50f52:	73 0c                	jae    50f60 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x980>
   50f54:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50f58:	72 c6                	jb     50f20 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x940>
   50f5a:	31 c9                	xor    ecx,ecx
   50f5c:	eb c7                	jmp    50f25 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x945>
   50f5e:	66 90                	xchg   ax,ax
   50f60:	4c 3b 6d d0          	cmp    r13,QWORD PTR [rbp-0x30]
   50f64:	73 0b                	jae    50f71 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x991>
   50f66:	48 8b 4d c8          	mov    rcx,QWORD PTR [rbp-0x38]
   50f6a:	42 0f b6 0c 29       	movzx  ecx,BYTE PTR [rcx+r13*1]
   50f6f:	eb 02                	jmp    50f73 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x993>
   50f71:	31 c9                	xor    ecx,ecx
   50f73:	48 8b 7d 18          	mov    rdi,QWORD PTR [rbp+0x18]
   50f77:	42 88 0c 27          	mov    BYTE PTR [rdi+r12*1],cl
   50f7b:	49 ff c5             	inc    r13
   50f7e:	49 ff c4             	inc    r12
   50f81:	4c 39 e2             	cmp    rdx,r12
   50f84:	75 b2                	jne    50f38 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x958>
   50f86:	48 83 c4 58          	add    rsp,0x58
   50f8a:	5b                   	pop    rbx
   50f8b:	41 5c                	pop    r12
   50f8d:	41 5d                	pop    r13
   50f8f:	41 5e                	pop    r14
   50f91:	41 5f                	pop    r15
   50f93:	5d                   	pop    rbp
   50f94:	c5 f8 77             	vzeroupper
   50f97:	c3                   	ret
   50f98:	48 8d 15 49 23 09 00 	lea    rdx,[rip+0x92349]        # e32e8 <__dso_handle+0xb98>
   50f9f:	48 89 cf             	mov    rdi,rcx
   50fa2:	c5 f8 77             	vzeroupper
   50fa5:	ff 15 2d 8b 09 00    	call   QWORD PTR [rip+0x98b2d]        # e9ad8 <_DYNAMIC+0x270>
   50fab:	48 8d 15 4e 23 09 00 	lea    rdx,[rip+0x9234e]        # e3300 <__dso_handle+0xbb0>
   50fb2:	4c 89 c7             	mov    rdi,r8
   50fb5:	c5 f8 77             	vzeroupper
   50fb8:	ff 15 1a 8b 09 00    	call   QWORD PTR [rip+0x98b1a]        # e9ad8 <_DYNAMIC+0x270>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
