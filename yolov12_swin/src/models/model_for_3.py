import torch
import torch.nn as nn
import timm

class SwinBackbone(nn.Module):
    def __init__(self, in_chans=4, variant='swin_small_patch4_window7_224', pretrained=True):
        super().__init__()
        self.model = timm.create_model(
            variant,
            pretrained=pretrained,
            features_only=True,
            in_chans=in_chans,
            out_indices=(1, 2, 3))
        self.feature_channels = self.model.feature_info.channels()
        print(f"[SwinBackbone] Feature channels: {self.feature_channels}")

    def forward(self, x):
        features = self.model(x)
        return [feat.permute(0, 3, 1, 2) for feat in features]  # Convert to [B, C, H, W]

class PANFPN(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels[0], 256, 1)
        self.conv2 = nn.Conv2d(in_channels[1], 512, 1)
        self.conv3 = nn.Conv2d(in_channels[2], 1024, 1)
        self.upsample = nn.Upsample(scale_factor=2, mode='nearest')
        self.upsample_conv3 = nn.Conv2d(1024, 512, 1)
        self.upsample_conv2 = nn.Conv2d(512, 256, 1)

    def forward(self, features):
        f1, f2, f3 = features
        f3 = self.conv3(f3)
        f3_up = self.upsample_conv3(self.upsample(f3))
        f2 = self.conv2(f2)
        f2 = f2 + f3_up
        f2_up = self.upsample_conv2(self.upsample(f2))
        f1 = self.conv1(f1)
        f1 = f1 + f2_up
        return [f1, f2, f3]

class DetectionHead(nn.Module):
    def __init__(self, in_channels, num_classes=1, num_anchors=3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 3, padding=1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(in_channels, num_anchors * (5 + num_classes), 1)
        )

    def forward(self, x):
        return self.conv(x)

class SegmentationHead(nn.Module):
    def __init__(self, in_channels, num_classes=1, output_size=(224, 224)):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, in_channels//2, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(in_channels//2, num_classes, 1)
        )
        # Calculate scale factor based on input size and feature map size
        self.upsample = nn.Upsample(size=output_size, mode='bilinear', align_corners=False)

    def forward(self, x):
        x = self.conv(x)
        return self.upsample(x)

class CustomYOLOv12(nn.Module):
    def __init__(self, num_classes_detection=1, num_classes_classification=2, 
                 in_chans=3, output_size=(224, 224)):
        super().__init__()
        self.backbone = SwinBackbone(in_chans=in_chans, pretrained=True)
        in_channels = self.backbone.feature_channels
        print(f"Backbone output channels: {in_channels}")
        
        self.neck = PANFPN(in_channels)
        
        # Detection heads for different scales
        self.detection_heads = nn.ModuleList([
            DetectionHead(256, num_classes=num_classes_detection),
            DetectionHead(512, num_classes=num_classes_detection),
            DetectionHead(1024, num_classes=num_classes_detection)
        ])
        
        # Segmentation head with upsampling to output size
        self.segmentation_head = SegmentationHead(256, num_classes=1, output_size=output_size)
        
        # Classification head
        self.classification_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(1024, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes_classification)
        )
        
        # Anchor boxes for different scales
        self.register_buffer('anchors', torch.tensor([
            [[20,20], [40,40], [80,80]],    # For 28x28 grid
            [[40,40], [80,80], [160,160]],  # For 14x14 grid
            [[80,80], [160,160], [320,320]] # For 7x7 grid
        ], dtype=torch.float32))
        
        # Store output size for reference
        self.output_size = output_size

    def forward(self, x):
        features = self.backbone(x)
        neck_features = self.neck(features)
        f1, f2, f3 = neck_features
        
        # Detection outputs at different scales
        detection = [
            self.detection_heads[0](f1),
            self.detection_heads[1](f2),
            self.detection_heads[2](f3)
        ]
        
        # Segmentation from highest resolution feature
        segmentation = self.segmentation_head(f1)
        
        # Classification from lowest resolution feature
        classification = self.classification_head(f3)
        
        return detection, segmentation, classification