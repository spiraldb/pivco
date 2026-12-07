
target/x86-prs/bin/candidate-decode-base-v50-v3:     file format elf64-x86-64


Disassembly of section .text:

00000000000505e0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2>:
   505e0:	55                   	push   rbp
   505e1:	48 89 e5             	mov    rbp,rsp
   505e4:	41 57                	push   r15
   505e6:	41 56                	push   r14
   505e8:	41 55                	push   r13
   505ea:	41 54                	push   r12
   505ec:	53                   	push   rbx
   505ed:	48 83 ec 28          	sub    rsp,0x28
   505f1:	49 89 ca             	mov    r10,rcx
   505f4:	48 89 75 b8          	mov    QWORD PTR [rbp-0x48],rsi
   505f8:	48 89 7d c8          	mov    QWORD PTR [rbp-0x38],rdi
   505fc:	48 89 55 c0          	mov    QWORD PTR [rbp-0x40],rdx
   50600:	48 81 fa 00 01 00 00 	cmp    rdx,0x100
   50607:	0f 92 c0             	setb   al
   5060a:	4c 89 45 d0          	mov    QWORD PTR [rbp-0x30],r8
   5060e:	49 81 f8 00 01 00 00 	cmp    r8,0x100
   50615:	0f 92 c1             	setb   cl
   50618:	08 c1                	or     cl,al
   5061a:	48 81 7d 10 00 01 00 	cmp    QWORD PTR [rbp+0x10],0x100
   50621:	00 
   50622:	0f 92 c0             	setb   al
   50625:	45 31 c0             	xor    r8d,r8d
   50628:	08 c8                	or     al,cl
   5062a:	74 0a                	je     50636 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x56>
   5062c:	31 c9                	xor    ecx,ecx
   5062e:	45 31 f6             	xor    r14d,r14d
   50631:	e9 61 05 00 00       	jmp    50b97 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5b7>
   50636:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   5063a:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   5063e:	45 31 f6             	xor    r14d,r14d
   50641:	31 c9                	xor    ecx,ecx
   50643:	48 8b 7d c8          	mov    rdi,QWORD PTR [rbp-0x38]
   50647:	4c 8d 25 32 c3 fc ff 	lea    r12,[rip+0xfffffffffffcc332]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   5064e:	66 90                	xchg   ax,ax
   50650:	4d 89 c5             	mov    r13,r8
   50653:	49 c1 ed 03          	shr    r13,0x3
   50657:	42 8b 14 2f          	mov    edx,DWORD PTR [rdi+r13*1]
   5065b:	42 8b 5c 2f 04       	mov    ebx,DWORD PTR [rdi+r13*1+0x4]
   50660:	0f b7 f2             	movzx  esi,dx
   50663:	f3 44 0f b8 de       	popcnt r11d,esi
   50668:	31 f6                	xor    esi,esi
   5066a:	f3 0f b8 f2          	popcnt esi,edx
   5066e:	44 0f b6 fa          	movzx  r15d,dl
   50672:	41 c1 e7 04          	shl    r15d,0x4
   50676:	c4 81 79 6f 14 27    	vmovdqa xmm2,XMMWORD PTR [r15+r12*1]
   5067c:	41 89 d7             	mov    r15d,edx
   5067f:	41 c1 ef 0c          	shr    r15d,0xc
   50683:	41 81 e7 f0 0f 00 00 	and    r15d,0xff0
   5068a:	c4 83 6d 38 14 27 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [r15+r12*1],0x1
   50691:	0f b6 c6             	movzx  eax,dh
   50694:	c1 ea 18             	shr    edx,0x18
   50697:	4c 8d 3d e2 d2 fc ff 	lea    r15,[rip+0xfffffffffffcd2e2]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   5069e:	c4 c2 79 59 1c d7    	vpbroadcastq xmm3,QWORD PTR [r15+rdx*8]
   506a4:	c4 c2 79 59 24 c7    	vpbroadcastq xmm4,QWORD PTR [r15+rax*8]
   506aa:	c4 e3 5d 38 db 01    	vinserti128 ymm3,ymm4,xmm3,0x1
   506b0:	c4 e3 7d 02 db cc    	vpblendd ymm3,ymm0,ymm3,0xcc
   506b6:	c5 e5 fc d2          	vpaddb ymm2,ymm3,ymm2
   506ba:	4c 89 f0             	mov    rax,r14
   506bd:	4c 29 d8             	sub    rax,r11
   506c0:	c4 81 7a 6f 1c 32    	vmovdqu xmm3,XMMWORD PTR [r10+r14*1]
   506c6:	c4 a3 65 38 5c 10 10 	vinserti128 ymm3,ymm3,XMMWORD PTR [rax+r10*1+0x10],0x1
   506cd:	01 
   506ce:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   506d2:	c4 c1 7a 6f 24 09    	vmovdqu xmm4,XMMWORD PTR [r9+rcx*1]
   506d8:	c4 c3 5d 38 24 03 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [r11+rax*1],0x1
   506df:	c4 e2 5d 00 e2       	vpshufb ymm4,ymm4,ymm2
   506e4:	c5 ed ef d1          	vpxor  ymm2,ymm2,ymm1
   506e8:	c4 e2 65 00 d2       	vpshufb ymm2,ymm3,ymm2
   506ed:	c5 ed eb d4          	vpor   ymm2,ymm2,ymm4
   506f1:	49 29 f6             	sub    r14,rsi
   506f4:	48 01 f1             	add    rcx,rsi
   506f7:	0f b7 c3             	movzx  eax,bx
   506fa:	45 31 db             	xor    r11d,r11d
   506fd:	f3 44 0f b8 d8       	popcnt r11d,eax
   50702:	31 f6                	xor    esi,esi
   50704:	f3 0f b8 f3          	popcnt esi,ebx
   50708:	0f b6 c3             	movzx  eax,bl
   5070b:	c1 e0 04             	shl    eax,0x4
   5070e:	c4 a1 79 6f 1c 20    	vmovdqa xmm3,XMMWORD PTR [rax+r12*1]
   50714:	89 d8                	mov    eax,ebx
   50716:	c1 e8 0c             	shr    eax,0xc
   50719:	25 f0 0f 00 00       	and    eax,0xff0
   5071e:	c4 a3 65 38 1c 20 01 	vinserti128 ymm3,ymm3,XMMWORD PTR [rax+r12*1],0x1
   50725:	0f b6 c7             	movzx  eax,bh
   50728:	c1 eb 18             	shr    ebx,0x18
   5072b:	c4 c2 79 59 24 df    	vpbroadcastq xmm4,QWORD PTR [r15+rbx*8]
   50731:	c4 c2 79 59 2c c7    	vpbroadcastq xmm5,QWORD PTR [r15+rax*8]
   50737:	c4 e3 55 38 e4 01    	vinserti128 ymm4,ymm5,xmm4,0x1
   5073d:	c4 e3 7d 02 e4 cc    	vpblendd ymm4,ymm0,ymm4,0xcc
   50743:	c5 dd fc db          	vpaddb ymm3,ymm4,ymm3
   50747:	4c 89 f0             	mov    rax,r14
   5074a:	4c 29 d8             	sub    rax,r11
   5074d:	c4 81 7a 6f 64 32 20 	vmovdqu xmm4,XMMWORD PTR [r10+r14*1+0x20]
   50754:	c4 a3 5d 38 64 10 30 	vinserti128 ymm4,ymm4,XMMWORD PTR [rax+r10*1+0x30],0x1
   5075b:	01 
   5075c:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   50760:	c4 c1 7a 6f 2c 09    	vmovdqu xmm5,XMMWORD PTR [r9+rcx*1]
   50766:	c4 c3 55 38 2c 03 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [r11+rax*1],0x1
   5076d:	c4 e2 55 00 eb       	vpshufb ymm5,ymm5,ymm3
   50772:	c5 e5 ef d9          	vpxor  ymm3,ymm3,ymm1
   50776:	c4 e2 5d 00 db       	vpshufb ymm3,ymm4,ymm3
   5077b:	c5 e5 eb dd          	vpor   ymm3,ymm3,ymm5
   5077f:	49 29 f6             	sub    r14,rsi
   50782:	48 01 f1             	add    rcx,rsi
   50785:	42 8b 54 2f 08       	mov    edx,DWORD PTR [rdi+r13*1+0x8]
   5078a:	0f b7 c2             	movzx  eax,dx
   5078d:	45 31 db             	xor    r11d,r11d
   50790:	f3 44 0f b8 d8       	popcnt r11d,eax
   50795:	31 f6                	xor    esi,esi
   50797:	f3 0f b8 f2          	popcnt esi,edx
   5079b:	0f b6 c2             	movzx  eax,dl
   5079e:	c1 e0 04             	shl    eax,0x4
   507a1:	c4 a1 79 6f 24 20    	vmovdqa xmm4,XMMWORD PTR [rax+r12*1]
   507a7:	89 d0                	mov    eax,edx
   507a9:	c1 e8 0c             	shr    eax,0xc
   507ac:	25 f0 0f 00 00       	and    eax,0xff0
   507b1:	c4 a3 5d 38 24 20 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [rax+r12*1],0x1
   507b8:	0f b6 c6             	movzx  eax,dh
   507bb:	c1 ea 18             	shr    edx,0x18
   507be:	c4 c2 79 59 2c d7    	vpbroadcastq xmm5,QWORD PTR [r15+rdx*8]
   507c4:	c4 c2 79 59 34 c7    	vpbroadcastq xmm6,QWORD PTR [r15+rax*8]
   507ca:	c4 e3 4d 38 ed 01    	vinserti128 ymm5,ymm6,xmm5,0x1
   507d0:	c4 e3 7d 02 ed cc    	vpblendd ymm5,ymm0,ymm5,0xcc
   507d6:	c5 d5 fc e4          	vpaddb ymm4,ymm5,ymm4
   507da:	4c 89 f0             	mov    rax,r14
   507dd:	4c 29 d8             	sub    rax,r11
   507e0:	c4 81 7a 6f 6c 32 40 	vmovdqu xmm5,XMMWORD PTR [r10+r14*1+0x40]
   507e7:	c4 a3 55 38 6c 10 50 	vinserti128 ymm5,ymm5,XMMWORD PTR [rax+r10*1+0x50],0x1
   507ee:	01 
   507ef:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   507f3:	c4 c1 7a 6f 34 09    	vmovdqu xmm6,XMMWORD PTR [r9+rcx*1]
   507f9:	c4 c3 4d 38 34 03 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [r11+rax*1],0x1
   50800:	c4 e2 4d 00 f4       	vpshufb ymm6,ymm6,ymm4
   50805:	c5 dd ef e1          	vpxor  ymm4,ymm4,ymm1
   50809:	c4 e2 55 00 e4       	vpshufb ymm4,ymm5,ymm4
   5080e:	c5 dd eb e6          	vpor   ymm4,ymm4,ymm6
   50812:	49 29 f6             	sub    r14,rsi
   50815:	48 01 f1             	add    rcx,rsi
   50818:	42 8b 54 2f 0c       	mov    edx,DWORD PTR [rdi+r13*1+0xc]
   5081d:	0f b7 c2             	movzx  eax,dx
   50820:	45 31 db             	xor    r11d,r11d
   50823:	f3 44 0f b8 d8       	popcnt r11d,eax
   50828:	31 f6                	xor    esi,esi
   5082a:	f3 0f b8 f2          	popcnt esi,edx
   5082e:	0f b6 c2             	movzx  eax,dl
   50831:	c1 e0 04             	shl    eax,0x4
   50834:	c4 a1 79 6f 2c 20    	vmovdqa xmm5,XMMWORD PTR [rax+r12*1]
   5083a:	89 d0                	mov    eax,edx
   5083c:	c1 e8 0c             	shr    eax,0xc
   5083f:	25 f0 0f 00 00       	and    eax,0xff0
   50844:	c4 a3 55 38 2c 20 01 	vinserti128 ymm5,ymm5,XMMWORD PTR [rax+r12*1],0x1
   5084b:	0f b6 c6             	movzx  eax,dh
   5084e:	c1 ea 18             	shr    edx,0x18
   50851:	c4 c2 79 59 34 d7    	vpbroadcastq xmm6,QWORD PTR [r15+rdx*8]
   50857:	c4 c2 79 59 3c c7    	vpbroadcastq xmm7,QWORD PTR [r15+rax*8]
   5085d:	c4 e3 45 38 f6 01    	vinserti128 ymm6,ymm7,xmm6,0x1
   50863:	c4 e3 7d 02 f6 cc    	vpblendd ymm6,ymm0,ymm6,0xcc
   50869:	c5 cd fc ed          	vpaddb ymm5,ymm6,ymm5
   5086d:	4c 89 f0             	mov    rax,r14
   50870:	4c 29 d8             	sub    rax,r11
   50873:	c4 81 7a 6f 74 32 60 	vmovdqu xmm6,XMMWORD PTR [r10+r14*1+0x60]
   5087a:	c4 a3 4d 38 74 10 70 	vinserti128 ymm6,ymm6,XMMWORD PTR [rax+r10*1+0x70],0x1
   50881:	01 
   50882:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   50886:	c4 c1 7a 6f 3c 09    	vmovdqu xmm7,XMMWORD PTR [r9+rcx*1]
   5088c:	c4 c3 45 38 3c 03 01 	vinserti128 ymm7,ymm7,XMMWORD PTR [r11+rax*1],0x1
   50893:	c4 e2 45 00 fd       	vpshufb ymm7,ymm7,ymm5
   50898:	c5 d5 ef e9          	vpxor  ymm5,ymm5,ymm1
   5089c:	c4 e2 4d 00 ed       	vpshufb ymm5,ymm6,ymm5
   508a1:	c5 d5 eb ef          	vpor   ymm5,ymm5,ymm7
   508a5:	49 29 f6             	sub    r14,rsi
   508a8:	48 01 f1             	add    rcx,rsi
   508ab:	42 8b 54 2f 10       	mov    edx,DWORD PTR [rdi+r13*1+0x10]
   508b0:	0f b7 c2             	movzx  eax,dx
   508b3:	45 31 db             	xor    r11d,r11d
   508b6:	f3 44 0f b8 d8       	popcnt r11d,eax
   508bb:	31 f6                	xor    esi,esi
   508bd:	f3 0f b8 f2          	popcnt esi,edx
   508c1:	0f b6 c2             	movzx  eax,dl
   508c4:	c1 e0 04             	shl    eax,0x4
   508c7:	c4 a1 79 6f 34 20    	vmovdqa xmm6,XMMWORD PTR [rax+r12*1]
   508cd:	89 d0                	mov    eax,edx
   508cf:	c1 e8 0c             	shr    eax,0xc
   508d2:	25 f0 0f 00 00       	and    eax,0xff0
   508d7:	c4 a3 4d 38 34 20 01 	vinserti128 ymm6,ymm6,XMMWORD PTR [rax+r12*1],0x1
   508de:	0f b6 c6             	movzx  eax,dh
   508e1:	c1 ea 18             	shr    edx,0x18
   508e4:	c4 c2 79 59 3c d7    	vpbroadcastq xmm7,QWORD PTR [r15+rdx*8]
   508ea:	c4 42 79 59 04 c7    	vpbroadcastq xmm8,QWORD PTR [r15+rax*8]
   508f0:	c4 e3 3d 38 ff 01    	vinserti128 ymm7,ymm8,xmm7,0x1
   508f6:	c4 e3 7d 02 ff cc    	vpblendd ymm7,ymm0,ymm7,0xcc
   508fc:	c5 c5 fc f6          	vpaddb ymm6,ymm7,ymm6
   50900:	4c 89 f0             	mov    rax,r14
   50903:	4c 29 d8             	sub    rax,r11
   50906:	c4 81 7a 6f bc 32 80 	vmovdqu xmm7,XMMWORD PTR [r10+r14*1+0x80]
   5090d:	00 00 00 
   50910:	c4 a3 45 38 bc 10 90 	vinserti128 ymm7,ymm7,XMMWORD PTR [rax+r10*1+0x90],0x1
   50917:	00 00 00 01 
   5091b:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   5091f:	c4 41 7a 6f 04 09    	vmovdqu xmm8,XMMWORD PTR [r9+rcx*1]
   50925:	c4 43 3d 38 04 03 01 	vinserti128 ymm8,ymm8,XMMWORD PTR [r11+rax*1],0x1
   5092c:	c4 62 3d 00 c6       	vpshufb ymm8,ymm8,ymm6
   50931:	c5 cd ef f1          	vpxor  ymm6,ymm6,ymm1
   50935:	c4 e2 45 00 f6       	vpshufb ymm6,ymm7,ymm6
   5093a:	c5 bd eb f6          	vpor   ymm6,ymm8,ymm6
   5093e:	49 29 f6             	sub    r14,rsi
   50941:	48 01 f1             	add    rcx,rsi
   50944:	42 8b 54 2f 14       	mov    edx,DWORD PTR [rdi+r13*1+0x14]
   50949:	0f b7 c2             	movzx  eax,dx
   5094c:	45 31 db             	xor    r11d,r11d
   5094f:	f3 44 0f b8 d8       	popcnt r11d,eax
   50954:	31 f6                	xor    esi,esi
   50956:	f3 0f b8 f2          	popcnt esi,edx
   5095a:	0f b6 c2             	movzx  eax,dl
   5095d:	c1 e0 04             	shl    eax,0x4
   50960:	c4 a1 79 6f 3c 20    	vmovdqa xmm7,XMMWORD PTR [rax+r12*1]
   50966:	89 d0                	mov    eax,edx
   50968:	c1 e8 0c             	shr    eax,0xc
   5096b:	25 f0 0f 00 00       	and    eax,0xff0
   50970:	c4 a3 45 38 3c 20 01 	vinserti128 ymm7,ymm7,XMMWORD PTR [rax+r12*1],0x1
   50977:	0f b6 c6             	movzx  eax,dh
   5097a:	c1 ea 18             	shr    edx,0x18
   5097d:	c4 42 79 59 04 d7    	vpbroadcastq xmm8,QWORD PTR [r15+rdx*8]
   50983:	c4 42 79 59 0c c7    	vpbroadcastq xmm9,QWORD PTR [r15+rax*8]
   50989:	c4 43 35 38 c0 01    	vinserti128 ymm8,ymm9,xmm8,0x1
   5098f:	c4 43 7d 02 c0 cc    	vpblendd ymm8,ymm0,ymm8,0xcc
   50995:	c5 bd fc ff          	vpaddb ymm7,ymm8,ymm7
   50999:	4c 89 f0             	mov    rax,r14
   5099c:	4c 29 d8             	sub    rax,r11
   5099f:	c4 01 7a 6f 84 32 a0 	vmovdqu xmm8,XMMWORD PTR [r10+r14*1+0xa0]
   509a6:	00 00 00 
   509a9:	c4 23 3d 38 84 10 b0 	vinserti128 ymm8,ymm8,XMMWORD PTR [rax+r10*1+0xb0],0x1
   509b0:	00 00 00 01 
   509b4:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   509b8:	c4 41 7a 6f 0c 09    	vmovdqu xmm9,XMMWORD PTR [r9+rcx*1]
   509be:	c4 43 35 38 0c 03 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [r11+rax*1],0x1
   509c5:	c4 62 35 00 cf       	vpshufb ymm9,ymm9,ymm7
   509ca:	c5 c5 ef f9          	vpxor  ymm7,ymm7,ymm1
   509ce:	c4 e2 3d 00 ff       	vpshufb ymm7,ymm8,ymm7
   509d3:	c5 b5 eb ff          	vpor   ymm7,ymm9,ymm7
   509d7:	49 29 f6             	sub    r14,rsi
   509da:	48 01 f1             	add    rcx,rsi
   509dd:	42 8b 54 2f 18       	mov    edx,DWORD PTR [rdi+r13*1+0x18]
   509e2:	0f b7 c2             	movzx  eax,dx
   509e5:	45 31 db             	xor    r11d,r11d
   509e8:	f3 44 0f b8 d8       	popcnt r11d,eax
   509ed:	31 f6                	xor    esi,esi
   509ef:	f3 0f b8 f2          	popcnt esi,edx
   509f3:	0f b6 c2             	movzx  eax,dl
   509f6:	c1 e0 04             	shl    eax,0x4
   509f9:	c4 21 79 6f 04 20    	vmovdqa xmm8,XMMWORD PTR [rax+r12*1]
   509ff:	89 d0                	mov    eax,edx
   50a01:	c1 e8 0c             	shr    eax,0xc
   50a04:	25 f0 0f 00 00       	and    eax,0xff0
   50a09:	c4 23 3d 38 04 20 01 	vinserti128 ymm8,ymm8,XMMWORD PTR [rax+r12*1],0x1
   50a10:	0f b6 c6             	movzx  eax,dh
   50a13:	c1 ea 18             	shr    edx,0x18
   50a16:	c4 42 79 59 0c d7    	vpbroadcastq xmm9,QWORD PTR [r15+rdx*8]
   50a1c:	c4 42 79 59 14 c7    	vpbroadcastq xmm10,QWORD PTR [r15+rax*8]
   50a22:	c4 43 2d 38 c9 01    	vinserti128 ymm9,ymm10,xmm9,0x1
   50a28:	c4 43 7d 02 c9 cc    	vpblendd ymm9,ymm0,ymm9,0xcc
   50a2e:	c4 41 35 fc c0       	vpaddb ymm8,ymm9,ymm8
   50a33:	4c 89 f0             	mov    rax,r14
   50a36:	4c 29 d8             	sub    rax,r11
   50a39:	c4 01 7a 6f 8c 32 c0 	vmovdqu xmm9,XMMWORD PTR [r10+r14*1+0xc0]
   50a40:	00 00 00 
   50a43:	c4 23 35 38 8c 10 d0 	vinserti128 ymm9,ymm9,XMMWORD PTR [rax+r10*1+0xd0],0x1
   50a4a:	00 00 00 01 
   50a4e:	49 8d 04 09          	lea    rax,[r9+rcx*1]
   50a52:	c4 41 7a 6f 14 09    	vmovdqu xmm10,XMMWORD PTR [r9+rcx*1]
   50a58:	c4 43 2d 38 14 03 01 	vinserti128 ymm10,ymm10,XMMWORD PTR [r11+rax*1],0x1
   50a5f:	c4 42 2d 00 d0       	vpshufb ymm10,ymm10,ymm8
   50a64:	c5 3d ef c1          	vpxor  ymm8,ymm8,ymm1
   50a68:	c4 42 35 00 c0       	vpshufb ymm8,ymm9,ymm8
   50a6d:	c4 41 3d eb c2       	vpor   ymm8,ymm8,ymm10
   50a72:	49 29 f6             	sub    r14,rsi
   50a75:	48 89 cb             	mov    rbx,rcx
   50a78:	48 01 f3             	add    rbx,rsi
   50a7b:	42 8b 54 2f 1c       	mov    edx,DWORD PTR [rdi+r13*1+0x1c]
   50a80:	0f b7 c2             	movzx  eax,dx
   50a83:	31 c9                	xor    ecx,ecx
   50a85:	f3 0f b8 c8          	popcnt ecx,eax
   50a89:	f3 44 0f b8 ea       	popcnt r13d,edx
   50a8e:	0f b6 c2             	movzx  eax,dl
   50a91:	c1 e0 04             	shl    eax,0x4
   50a94:	c4 21 79 6f 0c 20    	vmovdqa xmm9,XMMWORD PTR [rax+r12*1]
   50a9a:	89 d0                	mov    eax,edx
   50a9c:	c1 e8 0c             	shr    eax,0xc
   50a9f:	25 f0 0f 00 00       	and    eax,0xff0
   50aa4:	c4 23 35 38 0c 20 01 	vinserti128 ymm9,ymm9,XMMWORD PTR [rax+r12*1],0x1
   50aab:	0f b6 c6             	movzx  eax,dh
   50aae:	c1 ea 18             	shr    edx,0x18
   50ab1:	c4 42 79 59 14 d7    	vpbroadcastq xmm10,QWORD PTR [r15+rdx*8]
   50ab7:	c4 42 79 59 1c c7    	vpbroadcastq xmm11,QWORD PTR [r15+rax*8]
   50abd:	c4 43 25 38 d2 01    	vinserti128 ymm10,ymm11,xmm10,0x1
   50ac3:	c4 43 7d 02 d2 cc    	vpblendd ymm10,ymm0,ymm10,0xcc
   50ac9:	c4 41 2d fc c9       	vpaddb ymm9,ymm10,ymm9
   50ace:	c4 01 7a 6f 94 32 e0 	vmovdqu xmm10,XMMWORD PTR [r10+r14*1+0xe0]
   50ad5:	00 00 00 
   50ad8:	4c 89 f6             	mov    rsi,r14
   50adb:	49 29 ce             	sub    r14,rcx
   50ade:	c4 03 2d 38 94 16 f0 	vinserti128 ymm10,ymm10,XMMWORD PTR [r14+r10*1+0xf0],0x1
   50ae5:	00 00 00 01 
   50ae9:	49 8d 04 19          	lea    rax,[r9+rbx*1]
   50aed:	c4 41 7a 6f 1c 19    	vmovdqu xmm11,XMMWORD PTR [r9+rbx*1]
   50af3:	c4 63 25 38 1c 01 01 	vinserti128 ymm11,ymm11,XMMWORD PTR [rcx+rax*1],0x1
   50afa:	c4 42 25 00 d9       	vpshufb ymm11,ymm11,ymm9
   50aff:	c5 35 ef c9          	vpxor  ymm9,ymm9,ymm1
   50b03:	c4 42 2d 00 c9       	vpshufb ymm9,ymm10,ymm9
   50b08:	c4 41 35 eb cb       	vpor   ymm9,ymm9,ymm11
   50b0d:	4c 29 ee             	sub    rsi,r13
   50b10:	4c 8d b6 00 01 00 00 	lea    r14,[rsi+0x100]
   50b17:	48 8b 45 18          	mov    rax,QWORD PTR [rbp+0x18]
   50b1b:	c4 a1 7e 7f 14 00    	vmovdqu YMMWORD PTR [rax+r8*1],ymm2
   50b21:	c4 a1 7e 7f 5c 00 20 	vmovdqu YMMWORD PTR [rax+r8*1+0x20],ymm3
   50b28:	c4 a1 7e 7f 64 00 40 	vmovdqu YMMWORD PTR [rax+r8*1+0x40],ymm4
   50b2f:	c4 a1 7e 7f 6c 00 60 	vmovdqu YMMWORD PTR [rax+r8*1+0x60],ymm5
   50b36:	c4 a1 7e 7f b4 00 80 	vmovdqu YMMWORD PTR [rax+r8*1+0x80],ymm6
   50b3d:	00 00 00 
   50b40:	c4 a1 7e 7f bc 00 a0 	vmovdqu YMMWORD PTR [rax+r8*1+0xa0],ymm7
   50b47:	00 00 00 
   50b4a:	c4 21 7e 7f 84 00 c0 	vmovdqu YMMWORD PTR [rax+r8*1+0xc0],ymm8
   50b51:	00 00 00 
   50b54:	c4 21 7e 7f 8c 00 e0 	vmovdqu YMMWORD PTR [rax+r8*1+0xe0],ymm9
   50b5b:	00 00 00 
   50b5e:	4a 8d 0c 2b          	lea    rcx,[rbx+r13*1]
   50b62:	49 8d 80 00 02 00 00 	lea    rax,[r8+0x200]
   50b69:	49 81 c0 00 01 00 00 	add    r8,0x100
   50b70:	48 3b 45 c0          	cmp    rax,QWORD PTR [rbp-0x40]
   50b74:	77 21                	ja     50b97 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5b7>
   50b76:	48 81 c6 00 02 00 00 	add    rsi,0x200
   50b7d:	48 3b 75 d0          	cmp    rsi,QWORD PTR [rbp-0x30]
   50b81:	77 14                	ja     50b97 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5b7>
   50b83:	4a 8d 04 2b          	lea    rax,[rbx+r13*1]
   50b87:	48 05 00 01 00 00    	add    rax,0x100
   50b8d:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50b91:	0f 86 b9 fa ff ff    	jbe    50650 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x70>
   50b97:	49 8d 50 20          	lea    rdx,[r8+0x20]
   50b9b:	48 3b 55 c0          	cmp    rdx,QWORD PTR [rbp-0x40]
   50b9f:	0f 86 f6 00 00 00    	jbe    50c9b <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6bb>
   50ba5:	4d 89 c4             	mov    r12,r8
   50ba8:	4d 89 f7             	mov    r15,r14
   50bab:	49 8d 44 24 10       	lea    rax,[r12+0x10]
   50bb0:	4c 8b 75 c0          	mov    r14,QWORD PTR [rbp-0x40]
   50bb4:	4c 39 f0             	cmp    rax,r14
   50bb7:	0f 87 eb 01 00 00    	ja     50da8 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7c8>
   50bbd:	49 8d 47 10          	lea    rax,[r15+0x10]
   50bc1:	48 3b 45 d0          	cmp    rax,QWORD PTR [rbp-0x30]
   50bc5:	48 8b 75 b8          	mov    rsi,QWORD PTR [rbp-0x48]
   50bc9:	4c 8b 6d c8          	mov    r13,QWORD PTR [rbp-0x38]
   50bcd:	0f 87 d0 01 00 00    	ja     50da3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7c3>
   50bd3:	48 8d 41 10          	lea    rax,[rcx+0x10]
   50bd7:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50bdb:	0f 87 c2 01 00 00    	ja     50da3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7c3>
   50be1:	4c 8d 05 98 bd fc ff 	lea    r8,[rip+0xfffffffffffcbd98]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50be8:	48 8d 1d 91 cd fc ff 	lea    rbx,[rip+0xfffffffffffccd91]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50bef:	c5 f9 76 c0          	vpcmpeqd xmm0,xmm0,xmm0
   50bf3:	66 66 66 66 2e 0f 1f 	data16 data16 data16 cs nop WORD PTR [rax+rax*1+0x0]
   50bfa:	84 00 00 00 00 00 
   50c00:	4c 89 e0             	mov    rax,r12
   50c03:	48 c1 e8 03          	shr    rax,0x3
   50c07:	41 0f b7 44 05 00    	movzx  eax,WORD PTR [r13+rax*1+0x0]
   50c0d:	0f b6 f8             	movzx  edi,al
   50c10:	c4 81 7a 6f 0c 3a    	vmovdqu xmm1,XMMWORD PTR [r10+r15*1]
   50c16:	c4 c1 7a 6f 14 09    	vmovdqu xmm2,XMMWORD PTR [r9+rcx*1]
   50c1c:	c1 e7 04             	shl    edi,0x4
   50c1f:	31 d2                	xor    edx,edx
   50c21:	f3 0f b8 d0          	popcnt edx,eax
   50c25:	c1 e8 08             	shr    eax,0x8
   50c28:	c5 fa 7e 1c c3       	vmovq  xmm3,QWORD PTR [rbx+rax*8]
   50c2d:	c5 e1 73 fb 08       	vpslldq xmm3,xmm3,0x8
   50c32:	c4 a1 61 fc 1c 07    	vpaddb xmm3,xmm3,XMMWORD PTR [rdi+r8*1]
   50c38:	c4 e2 69 00 d3       	vpshufb xmm2,xmm2,xmm3
   50c3d:	c5 e1 ef d8          	vpxor  xmm3,xmm3,xmm0
   50c41:	c4 e2 71 00 cb       	vpshufb xmm1,xmm1,xmm3
   50c46:	c5 f1 eb ca          	vpor   xmm1,xmm1,xmm2
   50c4a:	48 8b 45 18          	mov    rax,QWORD PTR [rbp+0x18]
   50c4e:	c4 a1 7a 7f 0c 20    	vmovdqu XMMWORD PTR [rax+r12*1],xmm1
   50c54:	48 8d 04 0a          	lea    rax,[rdx+rcx*1]
   50c58:	4d 89 fb             	mov    r11,r15
   50c5b:	49 29 d3             	sub    r11,rdx
   50c5e:	4d 8d 7b 10          	lea    r15,[r11+0x10]
   50c62:	49 8d 7c 24 20       	lea    rdi,[r12+0x20]
   50c67:	49 83 c4 10          	add    r12,0x10
   50c6b:	4c 39 f7             	cmp    rdi,r14
   50c6e:	0f 87 3f 01 00 00    	ja     50db3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7d3>
   50c74:	49 83 c3 20          	add    r11,0x20
   50c78:	4c 3b 5d d0          	cmp    r11,QWORD PTR [rbp-0x30]
   50c7c:	0f 87 31 01 00 00    	ja     50db3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7d3>
   50c82:	48 01 ca             	add    rdx,rcx
   50c85:	48 83 c2 10          	add    rdx,0x10
   50c89:	48 89 c1             	mov    rcx,rax
   50c8c:	48 3b 55 10          	cmp    rdx,QWORD PTR [rbp+0x10]
   50c90:	0f 86 6a ff ff ff    	jbe    50c00 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x620>
   50c96:	e9 18 01 00 00       	jmp    50db3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7d3>
   50c9b:	4c 8d 2d de bc fc ff 	lea    r13,[rip+0xfffffffffffcbcde]        # 1c980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF0>
   50ca2:	48 8d 35 d7 cc fc ff 	lea    rsi,[rip+0xfffffffffffcccd7]        # 1d980 <_RNvNtCsjJQoeGsfN0W_5pivco4simd15X86_MERGE_SHUF1>
   50ca9:	c5 f9 ef c0          	vpxor  xmm0,xmm0,xmm0
   50cad:	c5 f5 76 c9          	vpcmpeqd ymm1,ymm1,ymm1
   50cb1:	48 8b 55 c8          	mov    rdx,QWORD PTR [rbp-0x38]
   50cb5:	66 66 2e 0f 1f 84 00 	data16 cs nop WORD PTR [rax+rax*1+0x0]
   50cbc:	00 00 00 00 
   50cc0:	4c 89 c0             	mov    rax,r8
   50cc3:	48 c1 e8 03          	shr    rax,0x3
   50cc7:	8b 1c 02             	mov    ebx,DWORD PTR [rdx+rax*1]
   50cca:	0f b7 c3             	movzx  eax,bx
   50ccd:	45 31 e4             	xor    r12d,r12d
   50cd0:	f3 44 0f b8 e0       	popcnt r12d,eax
   50cd5:	4d 8d 7e 20          	lea    r15,[r14+0x20]
   50cd9:	4c 89 f8             	mov    rax,r15
   50cdc:	4c 29 e0             	sub    rax,r12
   50cdf:	48 3b 45 d0          	cmp    rax,QWORD PTR [rbp-0x30]
   50ce3:	0f 87 bc fe ff ff    	ja     50ba5 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5c5>
   50ce9:	4a 8d 04 21          	lea    rax,[rcx+r12*1]
   50ced:	48 83 c0 10          	add    rax,0x10
   50cf1:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50cf5:	0f 87 aa fe ff ff    	ja     50ba5 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5c5>
   50cfb:	0f b6 c3             	movzx  eax,bl
   50cfe:	c1 e0 04             	shl    eax,0x4
   50d01:	c4 a1 79 6f 14 28    	vmovdqa xmm2,XMMWORD PTR [rax+r13*1]
   50d07:	89 d8                	mov    eax,ebx
   50d09:	c1 e8 0c             	shr    eax,0xc
   50d0c:	25 f0 0f 00 00       	and    eax,0xff0
   50d11:	c4 a3 6d 38 14 28 01 	vinserti128 ymm2,ymm2,XMMWORD PTR [rax+r13*1],0x1
   50d18:	89 d8                	mov    eax,ebx
   50d1a:	c1 e8 18             	shr    eax,0x18
   50d1d:	c4 e2 79 59 1c c6    	vpbroadcastq xmm3,QWORD PTR [rsi+rax*8]
   50d23:	4a 8d 04 21          	lea    rax,[rcx+r12*1]
   50d27:	c4 c1 7a 6f 24 09    	vmovdqu xmm4,XMMWORD PTR [r9+rcx*1]
   50d2d:	c4 c3 5d 38 24 01 01 	vinserti128 ymm4,ymm4,XMMWORD PTR [r9+rax*1],0x1
   50d34:	0f b6 c7             	movzx  eax,bh
   50d37:	c4 e2 79 59 2c c6    	vpbroadcastq xmm5,QWORD PTR [rsi+rax*8]
   50d3d:	c4 81 7a 6f 34 32    	vmovdqu xmm6,XMMWORD PTR [r10+r14*1]
   50d43:	4d 29 e6             	sub    r14,r12
   50d46:	c4 e3 55 38 db 01    	vinserti128 ymm3,ymm5,xmm3,0x1
   50d4c:	c4 e3 7d 02 db cc    	vpblendd ymm3,ymm0,ymm3,0xcc
   50d52:	c5 e5 fc d2          	vpaddb ymm2,ymm3,ymm2
   50d56:	c4 83 4d 38 5c 32 10 	vinserti128 ymm3,ymm6,XMMWORD PTR [r10+r14*1+0x10],0x1
   50d5d:	01 
   50d5e:	c4 e2 5d 00 e2       	vpshufb ymm4,ymm4,ymm2
   50d63:	c5 ed ef d1          	vpxor  ymm2,ymm2,ymm1
   50d67:	c4 e2 65 00 d2       	vpshufb ymm2,ymm3,ymm2
   50d6c:	c5 ed eb d4          	vpor   ymm2,ymm2,ymm4
   50d70:	48 8b 45 18          	mov    rax,QWORD PTR [rbp+0x18]
   50d74:	c4 a1 7e 7f 14 00    	vmovdqu YMMWORD PTR [rax+r8*1],ymm2
   50d7a:	31 c0                	xor    eax,eax
   50d7c:	f3 0f b8 c3          	popcnt eax,ebx
   50d80:	48 01 c1             	add    rcx,rax
   50d83:	49 29 c7             	sub    r15,rax
   50d86:	4d 8d 60 20          	lea    r12,[r8+0x20]
   50d8a:	49 83 c0 40          	add    r8,0x40
   50d8e:	4d 89 fe             	mov    r14,r15
   50d91:	4c 3b 45 c0          	cmp    r8,QWORD PTR [rbp-0x40]
   50d95:	4d 89 e0             	mov    r8,r12
   50d98:	0f 86 22 ff ff ff    	jbe    50cc0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x6e0>
   50d9e:	e9 08 fe ff ff       	jmp    50bab <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x5cb>
   50da3:	48 89 c8             	mov    rax,rcx
   50da6:	eb 0b                	jmp    50db3 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x7d3>
   50da8:	48 89 c8             	mov    rax,rcx
   50dab:	48 8b 75 b8          	mov    rsi,QWORD PTR [rbp-0x48]
   50daf:	4c 8b 6d c8          	mov    r13,QWORD PTR [rbp-0x38]
   50db3:	4c 89 f1             	mov    rcx,r14
   50db6:	4c 29 e1             	sub    rcx,r12
   50db9:	48 8d 14 08          	lea    rdx,[rax+rcx*1]
   50dbd:	48 3b 55 10          	cmp    rdx,QWORD PTR [rbp+0x10]
   50dc1:	77 6f                	ja     50e32 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x852>
   50dc3:	4c 01 f9             	add    rcx,r15
   50dc6:	48 3b 4d d0          	cmp    rcx,QWORD PTR [rbp-0x30]
   50dca:	77 66                	ja     50e32 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x852>
   50dcc:	4d 39 e6             	cmp    r14,r12
   50dcf:	0f 86 cd 00 00 00    	jbe    50ea2 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8c2>
   50dd5:	66 66 2e 0f 1f 84 00 	data16 cs nop WORD PTR [rax+rax*1+0x0]
   50ddc:	00 00 00 00 
   50de0:	4d 89 e0             	mov    r8,r12
   50de3:	49 c1 e8 03          	shr    r8,0x3
   50de7:	49 39 f0             	cmp    r8,rsi
   50dea:	0f 83 d7 00 00 00    	jae    50ec7 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8e7>
   50df0:	44 89 e1             	mov    ecx,r12d
   50df3:	80 e1 07             	and    cl,0x7
   50df6:	b2 01                	mov    dl,0x1
   50df8:	d2 e2                	shl    dl,cl
   50dfa:	31 c9                	xor    ecx,ecx
   50dfc:	45 31 db             	xor    r11d,r11d
   50dff:	43 84 54 05 00       	test   BYTE PTR [r13+r8*1+0x0],dl
   50e04:	4b 8d 14 3a          	lea    rdx,[r10+r15*1]
   50e08:	49 8d 3c 01          	lea    rdi,[r9+rax*1]
   50e0c:	48 0f 45 d7          	cmovne rdx,rdi
   50e10:	0f 94 c1             	sete   cl
   50e13:	41 0f 95 c3          	setne  r11b
   50e17:	4c 01 d8             	add    rax,r11
   50e1a:	49 01 cf             	add    r15,rcx
   50e1d:	0f b6 0a             	movzx  ecx,BYTE PTR [rdx]
   50e20:	48 8b 55 18          	mov    rdx,QWORD PTR [rbp+0x18]
   50e24:	42 88 0c 22          	mov    BYTE PTR [rdx+r12*1],cl
   50e28:	49 ff c4             	inc    r12
   50e2b:	4d 39 e6             	cmp    r14,r12
   50e2e:	75 b0                	jne    50de0 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x800>
   50e30:	eb 70                	jmp    50ea2 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8c2>
   50e32:	4d 39 e6             	cmp    r14,r12
   50e35:	77 21                	ja     50e58 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x878>
   50e37:	eb 69                	jmp    50ea2 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8c2>
   50e39:	0f 1f 80 00 00 00 00 	nop    DWORD PTR [rax+0x0]
   50e40:	41 0f b6 0c 01       	movzx  ecx,BYTE PTR [r9+rax*1]
   50e45:	48 8b 55 18          	mov    rdx,QWORD PTR [rbp+0x18]
   50e49:	42 88 0c 22          	mov    BYTE PTR [rdx+r12*1],cl
   50e4d:	48 ff c0             	inc    rax
   50e50:	49 ff c4             	inc    r12
   50e53:	4d 39 e6             	cmp    r14,r12
   50e56:	74 4a                	je     50ea2 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8c2>
   50e58:	4c 89 e1             	mov    rcx,r12
   50e5b:	48 c1 e9 03          	shr    rcx,0x3
   50e5f:	48 39 f1             	cmp    rcx,rsi
   50e62:	73 50                	jae    50eb4 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8d4>
   50e64:	41 0f b6 4c 0d 00    	movzx  ecx,BYTE PTR [r13+rcx*1+0x0]
   50e6a:	44 89 e2             	mov    edx,r12d
   50e6d:	83 e2 07             	and    edx,0x7
   50e70:	0f a3 d1             	bt     ecx,edx
   50e73:	73 0b                	jae    50e80 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8a0>
   50e75:	48 3b 45 10          	cmp    rax,QWORD PTR [rbp+0x10]
   50e79:	72 c5                	jb     50e40 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x860>
   50e7b:	31 c9                	xor    ecx,ecx
   50e7d:	eb c6                	jmp    50e45 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x865>
   50e7f:	90                   	nop
   50e80:	4c 3b 7d d0          	cmp    r15,QWORD PTR [rbp-0x30]
   50e84:	73 07                	jae    50e8d <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8ad>
   50e86:	43 0f b6 0c 3a       	movzx  ecx,BYTE PTR [r10+r15*1]
   50e8b:	eb 02                	jmp    50e8f <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x8af>
   50e8d:	31 c9                	xor    ecx,ecx
   50e8f:	48 8b 55 18          	mov    rdx,QWORD PTR [rbp+0x18]
   50e93:	42 88 0c 22          	mov    BYTE PTR [rdx+r12*1],cl
   50e97:	49 ff c7             	inc    r15
   50e9a:	49 ff c4             	inc    r12
   50e9d:	4d 39 e6             	cmp    r14,r12
   50ea0:	75 b6                	jne    50e58 <_RNvNtNtCsjJQoeGsfN0W_5pivco4simd3x8618merge_vec_vec_avx2+0x878>
   50ea2:	48 83 c4 28          	add    rsp,0x28
   50ea6:	5b                   	pop    rbx
   50ea7:	41 5c                	pop    r12
   50ea9:	41 5d                	pop    r13
   50eab:	41 5e                	pop    r14
   50ead:	41 5f                	pop    r15
   50eaf:	5d                   	pop    rbp
   50eb0:	c5 f8 77             	vzeroupper
   50eb3:	c3                   	ret
   50eb4:	48 8d 15 4d 23 09 00 	lea    rdx,[rip+0x9234d]        # e3208 <__dso_handle+0xb98>
   50ebb:	48 89 cf             	mov    rdi,rcx
   50ebe:	c5 f8 77             	vzeroupper
   50ec1:	ff 15 31 8b 09 00    	call   QWORD PTR [rip+0x98b31]        # e99f8 <_DYNAMIC+0x270>
   50ec7:	48 8d 15 52 23 09 00 	lea    rdx,[rip+0x92352]        # e3220 <__dso_handle+0xbb0>
   50ece:	4c 89 c7             	mov    rdi,r8
   50ed1:	c5 f8 77             	vzeroupper
   50ed4:	ff 15 1e 8b 09 00    	call   QWORD PTR [rip+0x98b1e]        # e99f8 <_DYNAMIC+0x270>

Disassembly of section .init:

Disassembly of section .fini:

Disassembly of section .plt:
