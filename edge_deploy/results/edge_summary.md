# AstuteEdit-Mamba Real-Hardware Edge Deployment Report

## 1. Tested Edge Platforms

| Platform | Arch | RAM (GB) | PyTorch | Power Sensor | Idle Power (W) | Temp Start/End (C) |
| :--- | :--- | ---: | :--- | :--- | ---: | :--- |
| Jetson Orin Nano (8GB), 15W | aarch64 | 7.16 | 1.12.0a0+2c916ef.nv22.3 | jetson_ina3221_sysfs | 6.05 | 47.2 -> 49.1 |
| Raspberry Pi 5B (4GB) | aarch64 | 3.95 | 2.15.0+cpu | rpi5_pmic_adc_regulated_sum | 1.83 | 44.6 -> 54.5 |

## 2. Per-Topology Real-Time Inference, Power & Commissioning (1-Thread CPU)

| Platform | Dataset | C | Nom Mean (ms) | Nom P99 (ms) | WCET Mean (ms) | WCET P99 (ms) | E2E CRC (ms) | Power (W) | Energy Nom (mJ/tick) | Energy WCET (mJ/tick) | Comm Ridge (s) | Comm Full (s) | RSS (MB) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Jetson Orin Nano (8GB), 15W | hai23 | 86 | 1.271 | 1.327 | 1.824 | 1.915 | 4.006 | 6.32 | 8.024 | 11.512 | 0.063 | 18.764 | 224.2 |
| Jetson Orin Nano (8GB), 15W | batadal | 43 | 1.166 | 1.245 | 1.610 | 1.675 | 3.670 | 8.07 | 9.587 | 10.162 | 0.027 | 14.320 | 455.3 |
| Jetson Orin Nano (8GB), 15W | lead1 | 84 | 1.256 | 1.321 | 1.796 | 1.873 | 3.978 | 6.37 | 7.961 | 11.416 | 0.056 | 18.411 | 467.9 |
| Jetson Orin Nano (8GB), 15W | skab | 8 | 1.054 | 1.112 | 1.421 | 1.479 | 2.064 | 6.34 | 6.721 | 9.078 | 0.006 | 10.772 | 482.4 |
| Raspberry Pi 5B (4GB) | hai23 | 86 | 2.687 | 2.761 | 3.946 | 4.022 | 7.391 | 4.90 | 13.509 | 20.385 | 0.073 | 9.017 | 291.6 |
| Raspberry Pi 5B (4GB) | batadal | 43 | 2.608 | 2.670 | 3.797 | 3.847 | 7.188 | 4.98 | 13.441 | 19.505 | 0.020 | 7.692 | 441.3 |
| Raspberry Pi 5B (4GB) | lead1 | 84 | 2.716 | 2.777 | 3.968 | 4.043 | 7.395 | 5.00 | 13.825 | 19.965 | 0.055 | 9.339 | 460.1 |
| Raspberry Pi 5B (4GB) | skab | 8 | 2.552 | 2.613 | 3.723 | 3.793 | 3.296 | 4.84 | 12.607 | 19.361 | 0.004 | 6.303 | 483.9 |

## 3. Lookback Horizon Scaling (C=86 HAI-23.05, 1-Thread CPU)

### Jetson Orin Nano (8GB), 15W (C=86)

| Model | L=32 (ms) | L=64 (ms) | L=128 (ms) | L=256 (ms) | L=512 (ms) | Scale (L512/L32) | L512 Energy (mJ/tick) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AstuteEdit_Nominal | 1.271 | 1.271 | 1.271 | 1.271 | 1.271 | 1.00x | 8.024 |
| AstuteEdit_WCET | 1.824 | 1.824 | 1.824 | 1.824 | 1.824 | 1.00x | 11.512 |
| SAITS | 1.545 | 2.628 | 5.278 | 12.499 | 38.405 | 24.86x | 362.275 |
| AnomalyTransformer | 0.933 | 1.742 | 3.804 | 10.120 | 33.307 | 35.69x | 303.833 |
| TranAD | 2.839 | 5.058 | 10.760 | 27.188 | 84.903 | 29.91x | 782.910 |
| ModernTCN | 14.585 | 16.460 | 20.413 | 28.701 | 44.537 | 3.05x | 402.415 |
| GDN | 0.517 | 0.550 | 0.566 | 0.621 | 0.694 | 1.34x | 6.486 |

### Raspberry Pi 5B (4GB) (C=86)

| Model | L=32 (ms) | L=64 (ms) | L=128 (ms) | L=256 (ms) | L=512 (ms) | Scale (L512/L32) | L512 Energy (mJ/tick) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| AstuteEdit_Nominal | 2.687 | 2.687 | 2.687 | 2.687 | 2.687 | 1.00x | 13.509 |
| AstuteEdit_WCET | 3.946 | 3.946 | 3.946 | 3.946 | 3.946 | 1.00x | 20.385 |
| SAITS | 2.689 | 3.145 | 4.555 | 9.687 | 28.241 | 10.50x | 107.822 |
| AnomalyTransformer | 2.039 | 2.412 | 3.481 | 7.738 | 24.870 | 12.20x | 86.514 |
| TranAD | 3.965 | 4.907 | 8.058 | 18.438 | 58.535 | 14.76x | 241.171 |
| ModernTCN | 6.836 | 8.022 | 10.398 | 16.176 | 26.335 | 3.85x | 90.781 |
| GDN | 0.401 | 0.420 | 0.441 | 0.502 | 0.624 | 1.55x | 3.512 |

## 4. 1-Thread CPU vs. CUDA GPU Comparison (HAI-23.05, C=86, B=1)

| Platform & Backend | Nom Mean (ms) | Nom P99 (ms) | WCET Mean (ms) | WCET P99 (ms) | Nom Power (W) | Nom Energy (mJ/tick) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Jetson Orin Nano (8GB), 15W [1-Thread ARM CPU] | 1.271 | 1.327 | 1.824 | 1.915 | 6.32 | 8.024 |
| Jetson Orin Nano (8GB), 15W [CUDA Orin] | 3.620 | 3.843 | 4.891 | 5.026 | 6.52 | 23.956 |

