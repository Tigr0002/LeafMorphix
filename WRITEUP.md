# LeafMorphix: write-up

## What I chose and why
LeafMorphix focuses on plant disease recognition from leaf images. I chose this topic because of its commercial potential and practical value for agriculture.The project targets tomato, potato, grape, corn, and apple because these crops are widely grown in my region and have several important diseases visible on leaves. My alternative idea was a machine learning model for an automated irrigation system. However, its implementation complexity and larger scope made it unsuitable for this project's timeframe.

## What I built
I built an end-to-end plant disease classification system based on MobileNetV3. The project includes a data preparation pipeline, model training and evaluation, and prediction on new images. To improve reliability, the system performs blur detection and returns a "not sure" result when prediction confidence is too low. A Gradio-based web demo allows users to upload leaf images and receive disease predictions.

## What worked
Adding real-world images was the most effective improvement. A PlantVillage-only model achieved a macro-F1 of 0.157 on real validation data, while training with real images increased this score to 0.754.

## What did not work
Training on PlantVillage images alone did not generalize well to real-world photos. Although background replacement and data augmentation improved robustness, they could not fully bridge the gap between laboratory and field images.

## What I would do differently
If starting again, I would collect real-world images from multiple datasets from day one and use PlantVillage only as a supplementary source for classes with limited data. This would likely improve generalization to real-world conditions.

## Results
| Setup | Real photos (val) | PlantVillage with DTD backgrounds (val) |
|---|---|---|
| Baseline: PlantVillage only, basic augmentation | 0.157 | 0.983 |
| PlantVillage only, strong augmentation | 0.280 | 0.969 |
| With real photos, basic augmentation | 0.731 | 0.979 |
| **Final: with real photos, strong augmentation** | **0.754** | 0.961 |