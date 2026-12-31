# Semi-supervised generative transformer (GenTF-SS)

My GenTF (`../kernel_gentf/`) that also learns from the test rows and the held-out rows of each fold, without ever reading their labels: the label is summed out of the loss. Fixed number of epochs, no early stopping, about 6 hours on a T4 GPU.

| Token order | 5-fold AUC |
|---|---|
| Reversed columns | 0.83607 |
| CSV order | 0.83549 |

Both are used in `../kernel_stack_final/`, where they add 0.000008 to the plus stack on their own.
