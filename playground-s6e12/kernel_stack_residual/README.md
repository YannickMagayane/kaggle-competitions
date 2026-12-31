# Second-level correction (no gain, not submitted)

Can shallow trees or a small neural network correct the errors of the final linear stack (`../kernel_stack_final/`)? The settings were fixed in advance.

| Model on top of the linear stack (0.837812) | Split 43 | Split 44 |
|---|---|---|
| LightGBM on the raw features | 0.837761 | 0.837768 |
| LightGBM, raw features shuffled (control) | 0.837782 | 0.837783 |
| Small neural network on the model logits | 0.837812 | 0.837810 |
| Mean of the trees and the network | 0.837789 | 0.837791 |

No: the trees are worse and the network changes nothing.
