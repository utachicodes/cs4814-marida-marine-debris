# Feature ablation results

Gap = West Africa − MARIDA test (negative = lost under domain shift). Δ vs bands = debris F1 change from adding engineered features. – = split not evaluated or no debris pixels labelled. False alarms = share of labelled non-debris pixels predicted as Marine Debris.

| Model | Features | Debris F1 (test) | Debris F1 (W. Africa) | Gap | Δ vs bands (test) | mIoU (test) | mIoU (W. Africa) | Gap | False alarms (test) | False alarms (W. Africa) |
|:--|:--|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| RF | bands | 0.701 | – | – | +0.000 | 0.581 | 0.234 | -0.347 | 0.08% | 0.00% |
| RF | bands+indices | 0.791 | – | – | +0.090 | 0.604 | 0.223 | -0.382 | 0.05% | 0.00% |
| RF | bands+indices+pca | 0.784 | – | – | +0.083 | 0.596 | 0.238 | -0.357 | 0.05% | 0.00% |
| RF | bands+indices+pca+sam | 0.803 | – | – | +0.102 | 0.592 | 0.247 | -0.346 | 0.05% | 0.00% |
| U-Net | bands | 0.353 | – | – | +0.000 | 0.446 | 0.237 | -0.209 | 0.41% | 0.01% |
| U-Net | bands+indices | 0.615 | – | – | +0.261 | 0.512 | 0.280 | -0.232 | 0.12% | 0.00% |
| U-Net | bands+indices+pca | 0.584 | – | – | +0.230 | 0.457 | 0.271 | -0.187 | 0.14% | 0.00% |
| U-Net | bands+indices+pca+sam | 0.735 | – | – | +0.382 | 0.539 | 0.296 | -0.242 | 0.05% | 0.00% |
