# Neural cancellation challenger

Manual and PyTorch parameter counts both equal 4,609. We reuse the champion's fitted order transformation as specified. The preprocessing statistics use all training orders, while the network's weights and stopping rule use separate splits. Weighted BCE uses the inner training class ratio.

|    epoch |   training_loss |   validation_AP |      lr |
|---------:|----------------:|----------------:|--------:|
|  1.00000 |         1.30806 |         0.16846 | 0.00100 |
|  2.00000 |         1.15530 |         0.21492 | 0.00100 |
|  3.00000 |         1.10066 |         0.23088 | 0.00100 |
|  4.00000 |         1.06012 |         0.24078 | 0.00100 |
|  5.00000 |         1.02522 |         0.24175 | 0.00100 |
|  6.00000 |         1.00139 |         0.25102 | 0.00100 |
|  7.00000 |         0.97542 |         0.25611 | 0.00100 |
|  8.00000 |         0.96270 |         0.25437 | 0.00100 |
|  9.00000 |         0.94538 |         0.26632 | 0.00100 |
| 10.00000 |         0.92393 |         0.25195 | 0.00100 |
| 11.00000 |         0.90919 |         0.26220 | 0.00100 |
| 12.00000 |         0.89738 |         0.25823 | 0.00100 |
| 13.00000 |         0.87247 |         0.25690 | 0.00010 |
| 14.00000 |         0.87268 |         0.25793 | 0.00010 |
| 15.00000 |         0.87192 |         0.25591 | 0.00010 |
| 16.00000 |         0.86798 |         0.25746 | 0.00001 |
| 17.00000 |         0.86745 |         0.25699 | 0.00001 |

Stopped after 17 epochs (patience exhausted). Reloaded logits agree with the best checkpoint within 1e-6.

| model    |      AP |   threshold |   TN |   FP |   FN |   TP |   precision |   recall |      F1 |   cost_per_1000 |
|:---------|--------:|------------:|-----:|-----:|-----:|-----:|------------:|---------:|--------:|----------------:|
| Champion | 0.33856 |     0.60000 | 1922 |  313 |   67 |   90 |     0.22333 |  0.57325 | 0.32143 |      5323.99666 |
| MLP      | 0.28903 |     0.67000 | 2006 |  229 |   86 |   71 |     0.23667 |  0.45223 | 0.31072 |      5750.41806 |

Keep the champion in service. Test AP was 0.3386 against 0.2890; costs per 1,000 were INR 5324 and 5750. The champion already has a supported explanation workflow. The challenger would need stable gains across repeat splits to justify a second serving stack.
