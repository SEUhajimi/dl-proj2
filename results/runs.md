| run | kind | tpl | start | settings | val start | val (best / SFT) | val last | time (s) |
|---|---|---|---|---|---|---|---|---|
| e1_baseline | GRPO | C | base | q,v r=8 a=16; G=4 P=8 lr=5e-05 beta=0.04 reward=starter tok=64 loss=grpo os=1 best@150 | 0.390 (0.65/0.28/0.24) | 0.503 (0.97/0.47/0.07) | 0.503 (0.97/0.47/0.07) | 323 |
| e2_len128 | GRPO | C | base | q,v r=8 a=16; G=4 P=8 lr=5e-05 beta=0.04 reward=starter tok=128 loss=grpo os=1 best@75 | 0.390 (0.65/0.28/0.24) | 0.513 (0.97/0.49/0.08) | 0.510 (0.97/0.49/0.07) | 328 |
| g2_p8b_gentle | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=8 P=8 lr=3e-06 beta=0.1 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@10 | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 502 |
| g_p10b | GRPO | G | p10b_G_goat_r2 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@75 | 0.967 (1.00/0.97/0.93) | 0.973 (1.00/0.98/0.94) | 0.970 (1.00/0.98/0.93) | 1428 |
| g_p8a_E_r4 | GRPO | E | p8a_E_r4 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@50 | 0.987 (0.99/1.00/0.97) | 0.990 (0.99/1.00/0.98) | 0.990 (0.99/1.00/0.98) | 1286 |
| g_p8b_E_r4_mlp2 | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@100 | 0.993 (1.00/1.00/0.98) | 0.987 (1.00/0.99/0.97) | 0.987 (1.00/0.99/0.97) | 1400 |
| g_p8c_E_r3_mlp2 | GRPO | E | p8c_E_r3_mlp2 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@150 | 0.987 (1.00/0.98/0.98) | 0.987 (1.00/0.99/0.97) | 0.987 (1.00/0.99/0.97) | 1439 |
| g_p9c_G_r3 | GRPO | G | p9c_G_r3 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@25 | 0.980 (0.99/1.00/0.95) | 0.983 (0.99/1.00/0.96) | 0.977 (0.99/1.00/0.94) | 1308 |
| p10a_G_goat | SFT | G | p9c_G_r3 | all-linear r=1 (MLP r=2) a=8; rank=goat k=24 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.967 (1.00/0.98/0.92) | – | 2234 |
| p10b_G_goat_r2 | SFT | G | p10a_G_goat | all-linear r=1 (MLP r=2) a=8; rank=goat k=24 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.967 (1.00/0.97/0.93) | – | 2149 |
| p11a_focus_lr5e6 | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=16 P=8 lr=5e-06 beta=0.1 reward=binary tok=128 loss=grpo os=2 focus best@10 | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 980 |
| p11b_focus_lr1e5 | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=16 P=8 lr=1e-05 beta=0.1 reward=binary tok=128 loss=grpo os=2 focus best@20 | 0.993 (1.00/1.00/0.98) | 0.997 (1.00/1.00/0.99) | 0.997 (1.00/1.00/0.99) | 1016 |
| p12a_dapo_focus | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=16 P=32 lr=1e-05 beta=0.0 reward=binary tok=128 loss=dapo os=2 focus best@5 | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 1781 |
| p12b_dapo_focus_kl | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=16 P=32 lr=1e-05 beta=0.04 reward=binary tok=128 loss=dapo os=2 focus best@5 | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 0.993 (1.00/1.00/0.98) | 1784 |
| p12c_dapo_full | GRPO | E | p8b_E_r4_mlp2 | (from start adapter); G=16 P=32 lr=1e-05 beta=0.0 reward=binary tok=128 loss=dapo os=2 best@15 | 0.993 (1.00/1.00/0.98) | 0.990 (1.00/0.99/0.98) | 0.987 (1.00/0.99/0.97) | 1377 |
| p2a_sftC | SFT | C | base | q,v r=8 a=16; rank=None k=8 ep=2 lr=0.0002 | – | 0.930 (0.98/0.95/0.86) | – | 294 |
| p2c_sftD_detail | SFT | D | base | q,v r=8 a=16; rank=detail k=16 ep=2 lr=0.0002 | – | 0.940 (0.97/0.97/0.88) | – | 657 |
| p2d_star2 | SFT | D | p2c_sftD_detail | q,v r=8 a=16; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.977 (1.00/0.97/0.96) | – | 849 |
| p2e_mlp_r2 | SFT | D | reuse p2d_star2 | gate,up,down r=2 a=4; rank=steps k=8 ep=2 lr=0.0002 | – | 0.973 (1.00/0.98/0.94) | – | 134 |
| p2f_all_r1 | SFT | D | reuse p2d_star2 | all-linear r=1 a=2; rank=steps k=8 ep=2 lr=0.0002 | – | 0.987 (1.00/0.99/0.97) | – | 182 |
| p3a_sftC_grpo | GRPO | C | p2a_sftC | (from start adapter); G=4 P=8 lr=5e-05 beta=0.04 reward=starter tok=64 loss=grpo os=1 best@150 | 0.930 (0.98/0.95/0.86) | 0.950 (0.99/0.99/0.87) | 0.947 (1.00/0.97/0.87) | 539 |
| p3c_sftC_grpo_hard | GRPO | C | p2a_sftC | (from start adapter); G=8 P=8 lr=5e-05 beta=0.04 reward=starter tok=128 loss=grpo os=1 w={'easy': 1, 'medium': 2, 'hard': 3} best@300 | 0.930 (0.98/0.95/0.86) | 0.947 (0.99/0.98/0.87) | 0.947 (0.99/0.98/0.87) | 1463 |
| p3d_sftD_grpo_ds | GRPO | D | p2c_sftD_detail | (from start adapter); G=8 P=8 lr=5e-05 beta=0.04 reward=starter tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@50 | 0.940 (0.97/0.97/0.88) | 0.977 (1.00/0.97/0.96) | 0.973 (0.99/0.97/0.96) | 945 |
| p3e_star2_grpo_ds | GRPO | D | p2d_star2 | (from start adapter); G=8 P=8 lr=5e-05 beta=0.04 reward=starter tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@25 | 0.977 (1.00/0.97/0.96) | 0.980 (1.00/0.98/0.96) | 0.980 (1.00/0.98/0.96) | 748 |
| p3f_allr1_grpo_ds | GRPO | D | p2f_all_r1 | (from start adapter); G=8 P=8 lr=5e-05 beta=0.04 reward=starter tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@25 | 0.987 (1.00/0.99/0.97) | 0.980 (1.00/0.98/0.96) | 0.977 (1.00/0.97/0.96) | 1196 |
| p3g_allr1_binary | GRPO | D | p2f_all_r1 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@50 | 0.987 (1.00/0.99/0.97) | 0.987 (1.00/0.99/0.97) | 0.987 (1.00/0.99/0.97) | 1525 |
| p3h_allr1_starter | GRPO | D | p2f_all_r1 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=starter tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@25 | 0.987 (1.00/0.99/0.97) | 0.983 (1.00/0.98/0.97) | 0.980 (1.00/0.97/0.97) | 1520 |
| p4a_E_r1 | SFT | E | base | all-linear r=1 a=2; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.903 (0.99/0.99/0.73) | – | 692 |
| p4b_E_r2 | SFT | E | reuse runs | all-linear r=1 a=2; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.960 (1.00/1.00/0.88) | – | 163 |
| p4c_E_r3 | SFT | E | p4b_E_r2 | all-linear r=1 a=2; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.983 (1.00/1.00/0.95) | – | 1225 |
| p4d_E_grpo_binary | GRPO | E | p4c_E_r3 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@25 | 0.983 (1.00/1.00/0.95) | 0.987 (1.00/1.00/0.96) | 0.980 (1.00/1.00/0.94) | 1604 |
| p5a_F_r1 | SFT | F | base | all-linear r=1 a=2; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.910 (0.99/0.98/0.76) | – | 863 |
| p5b_F_r2 | SFT | F | p5a_F_r1 | all-linear r=1 a=2; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.963 (1.00/0.98/0.91) | – | 1574 |
| p5c_F_r3 | SFT | F | p5b_F_r2 | all-linear r=1 a=2; rank=canonical k=16 ep=2 lr=0.0002 | – | 0.977 (0.99/0.98/0.96) | – | 1559 |
| p6a_E_alpha8 | SFT | E | reuse p4c_E_r3 | all-linear r=1 a=8; rank=steps k=8 ep=2 lr=0.0002 | – | 0.983 (1.00/0.99/0.96) | – | 163 |
| p6b_E_ep4 | SFT | E | reuse p4c_E_r3 | all-linear r=1 a=2; rank=steps k=8 ep=4 lr=0.0002 | – | 0.977 (1.00/0.99/0.94) | – | 369 |
| p6c_E_hardx2 | SFT | E | reuse p4c_E_r3 | all-linear r=1 a=2; rank=steps k=8 ep=2 lr=0.0002 repeat={'hard': 2} | – | 0.987 (1.00/1.00/0.96) | – | 236 |
| p6d_E_a8_ep4_hx2 | SFT | E | reuse p4c_E_r3 | all-linear r=1 a=8; rank=steps k=8 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.987 (1.00/0.99/0.97) | – | 482 |
| p7a_grpo_p6d | GRPO | E | p6d_E_a8_ep4_hx2 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@100 | 0.987 (1.00/0.99/0.97) | 0.990 (1.00/0.99/0.98) | 0.990 (1.00/0.99/0.98) | 1202 |
| p7b_grpo_p6c | GRPO | E | p6c_E_hardx2 | (from start adapter); G=8 P=8 lr=1e-05 beta=0.04 reward=binary tok=128 loss=grpo os=3 w={'easy': 1, 'medium': 2, 'hard': 3} best@25 | 0.987 (1.00/1.00/0.96) | 0.990 (1.00/1.00/0.97) | 0.990 (1.00/1.00/0.97) | 1327 |
| p8a_E_r4 | SFT | E | p7a_grpo_p6d | all-linear r=1 a=8; rank=canonical k=16 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.987 (0.99/1.00/0.97) | – | 1535 |
| p8b_E_r4_mlp2 | SFT | E | reuse p8a_E_r4 | all-linear r=1 (MLP r=2) a=8; rank=steps k=8 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.993 (1.00/1.00/0.98) | – | 512 |
| p8c_E_r3_mlp2 | SFT | E | reuse p4c_E_r3 | all-linear r=1 (MLP r=2) a=8; rank=steps k=8 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.987 (1.00/0.98/0.98) | – | 472 |
| p9a_G_r1 | SFT | G | p7a_grpo_p6d | all-linear r=1 a=8; rank=canonical k=16 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.973 (1.00/0.97/0.95) | – | 2051 |
| p9b_G_r2 | SFT | G | p9a_G_r1 | all-linear r=1 a=8; rank=canonical k=16 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.970 (0.98/0.99/0.94) | – | 1916 |
| p9c_G_r3 | SFT | G | p9b_G_r2 | all-linear r=1 a=8; rank=canonical k=16 ep=4 lr=0.0002 repeat={'hard': 2} | – | 0.980 (0.99/1.00/0.95) | – | 1679 |
| smoke | GRPO | C | base | q,v r=8 a=16; G=4 P=8 lr=5e-05 beta=0.04 reward=starter tok=64 loss=grpo os=1 best@5 | 0.390 (0.65/0.28/0.24) | 0.397 (0.70/0.34/0.15) | 0.397 (0.70/0.34/0.15) | 8 |
| smoke_ds | GRPO | D | p2c_sftD_detail | (from start adapter); G=4 P=8 lr=5e-05 beta=0.04 reward=starter tok=64 loss=grpo os=3 best@3 | 0.940 (0.97/0.97/0.88) | 0.937 (0.97/0.97/0.87) | 0.937 (0.97/0.97/0.87) | 10 |
