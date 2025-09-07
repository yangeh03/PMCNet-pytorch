import torch
import torch.nn as nn
from efficientnet_pytorch import EfficientNet

class ConvUnit(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(ConvUnit, self).__init__()
        # 改
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=3, stride=1, padding=1)
        self.activation = nn.LeakyReLU(0.0)

    def forward(self, x):
        x = self.conv(x)
        x = self.activation(x)
        return x

class ConvBlock(nn.Module):
    def __init__(self, in_channel, out_channel):
        super(ConvBlock, self).__init__()
        #改
        self.unit1 = ConvUnit(in_channel,out_channel)
        #改
        self.unit2 = ConvUnit(out_channel, out_channel)

    def forward(self, x):
        x = self.unit1(x)
        x = self.unit2(x)
        return x

class UpsampleConv(nn.Module):
    def __init__(self,in_channel,out_channel):
        super(UpsampleConv, self).__init__()
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        self.conv = nn.Conv2d(in_channel, out_channel, kernel_size=1, stride=1, padding=0)
        self.activation = nn.LeakyReLU(0.0)

    def forward(self, x):
        x = self.upsample(x)
        x = self.conv(x)
        x = self.activation(x)
        return x

class SkipBlock(nn.Module):
    def forward(self, de, en):
        return de + en

class DABBlock(nn.Module):
    def __init__(self, in_channnel):
        super(DABBlock, self).__init__()
        self.ca_pool = nn.AdaptiveAvgPool2d(1)
        self.ca_dense = nn.Linear(in_channnel, in_channnel)
        self.sa_conv = nn.Conv2d(in_channnel, 1, kernel_size=1, stride=1, padding=0)
        self.pa_conv = nn.Conv2d(in_channnel, in_channnel, kernel_size=1, stride=1, padding=0)

    def forward(self, x):
        shape = x.shape

        # Channel Attention
        ca = self.ca_pool(x).view(shape[0], shape[1])
        ca = torch.sigmoid(self.ca_dense(ca)).view(shape[0], shape[1], 1, 1)
        ca = x * ca

        # Spatial Attention
        sa = torch.mean(x, dim=1, keepdim=True)
        sa = torch.sigmoid(sa)
        sa = x * sa

        # Pixel Attention
        pa = torch.sigmoid(self.pa_conv(x))
        pa = x * pa

        return ca + sa + pa

class PFF3(nn.Module):
    def __init__(self, pre_channel, cur_channel, nex_channel):
        super(PFF3, self).__init__()
        self.down = nn.Sequential(
            nn.Conv2d(pre_channel, pre_channel, kernel_size=2, stride=2, padding=0, groups=pre_channel),
            nn.Conv2d(pre_channel, cur_channel, kernel_size=1, stride=1, padding=0)
        )
        self.up = nn.Sequential(
            nn.Conv2d(nex_channel, cur_channel, kernel_size=1, stride=1, padding=0),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        self.dab = DABBlock(cur_channel*2)
        self.conv = nn.Conv2d(cur_channel*2, cur_channel, kernel_size=1, stride=1, padding=0)
        self.activation = nn.LeakyReLU(0.0)

    def forward(self, pre, cur, nex):
        down = self.down(pre)
        up = self.up(nex)

        mul_low = down * cur
        mul_high = up * cur

        concat = torch.cat([mul_low, mul_high], dim=1)
        att = self.dab(concat)
        x = self.conv(att)
        x = self.activation(x)
        return x

class PFF2Pre(nn.Module):
    def __init__(self, cur_channel, nex_channel):
        super(PFF2Pre, self).__init__()
        self.up = nn.Sequential(
            nn.Conv2d(nex_channel, cur_channel, kernel_size=1, stride=1, padding=0),
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        )
        self.dab = DABBlock(cur_channel*2)
        self.conv = nn.Conv2d(cur_channel*2, cur_channel, kernel_size=1, stride=1, padding=0)
        self.activation = nn.LeakyReLU(0.0)

    def forward(self, cur, nex):
        up = self.up(nex)
        mul = cur * up

        concat = torch.cat([cur, mul], dim=1)
        att = self.dab(concat)
        x = self.conv(att)
        x = self.activation(x)
        return x

class PFF2Nex(nn.Module):
    def __init__(self, pre_channel, cur_channel):
        super(PFF2Nex, self).__init__()
        self.down = nn.Sequential(
            nn.Conv2d(pre_channel, pre_channel, kernel_size=2, stride=2, padding=0, groups=pre_channel),
            nn.Conv2d(pre_channel, cur_channel, kernel_size=1, stride=1, padding=0)
        )
        self.dab = DABBlock(cur_channel*2)
        self.conv = nn.Conv2d(cur_channel*2, cur_channel, kernel_size=1, stride=1, padding=0)
        self.activation = nn.LeakyReLU(0.0)

    def forward(self, pre, cur):
        down = self.down(pre)
        mul = cur * down

        concat = torch.cat([cur, mul], dim=1)
        att = self.dab(concat)
        x = self.conv(att)
        x = self.activation(x)
        return x

class PMCNet(nn.Module):
    def __init__(self, img_rows, img_cols, color_type, num_class):
        super(PMCNet, self).__init__()
        self.base_model = EfficientNet.from_pretrained('efficientnet-b0')
        nb_filter = [32, 96, 144, 240, 672]

        self.pff_2_nex = PFF2Nex(nb_filter[3], nb_filter[4])
        self.pff_3_1 = PFF3(nb_filter[2], nb_filter[3], nb_filter[4])
        self.pff_3_2 = PFF3(nb_filter[1], nb_filter[2], nb_filter[3])
        self.pff_2_pre = PFF2Pre(nb_filter[1], nb_filter[2])

        self.upsample_conv_4 = UpsampleConv(nb_filter[4], nb_filter[3])
        self.conv_block_4 = ConvBlock(nb_filter[3], nb_filter[3])

        self.upsample_conv_3 = UpsampleConv(nb_filter[3], nb_filter[2])
        self.conv_block_3 = ConvBlock(nb_filter[2], nb_filter[2])

        self.upsample_conv_2 = UpsampleConv(nb_filter[2], nb_filter[1])
        self.conv_block_2 = ConvBlock(nb_filter[1], nb_filter[1])

        self.upsample_conv_1 = UpsampleConv(nb_filter[1], nb_filter[1])
        self.upsample_conv_0 = UpsampleConv(nb_filter[1], color_type)
        self.conv_block_1 = ConvBlock(color_type, color_type)

        self.final_conv = nn.Conv2d(color_type, num_class, kernel_size=1, stride=1, padding=0)

        # 注册钩子函数
        self.feature_maps = {}
        self.base_model._blocks[1]._swish1.register_forward_hook(self.save_feature('conv2_1'))
        self.base_model._blocks[3]._swish1.register_forward_hook(self.save_feature('conv3_1'))
        self.base_model._blocks[5]._swish1.register_forward_hook(self.save_feature('conv4_1'))
        self.base_model._blocks[11]._swish1.register_forward_hook(self.save_feature('conv5_1'))

    def save_feature(self, name):
        def hook(module, input, output):
            self.feature_maps[name] = output
        return hook

    def forward(self, x):
        _ = self.base_model(x)

        conv2_1 = self.feature_maps['conv2_1']
        conv3_1 = self.feature_maps['conv3_1']
        conv4_1 = self.feature_maps['conv4_1']
        conv5_1 = self.feature_maps['conv5_1']

        conv5_1_Att_PFF = self.pff_2_nex(conv4_1, conv5_1)
        conv4_1_Att_PFF = self.pff_3_1(conv3_1, conv4_1, conv5_1)
        conv3_1_Att_PFF = self.pff_3_2(conv2_1, conv3_1, conv4_1)
        conv2_1_Att_PFF = self.pff_2_pre(conv2_1, conv3_1)

        conv2_1_Att_PFF += conv2_1
        conv3_1_Att_PFF += conv3_1
        conv4_1_Att_PFF += conv4_1
        conv5_1_Att_PFF += conv5_1

        de4 = self.upsample_conv_4(conv5_1_Att_PFF)
        concat4 = SkipBlock()(de4, conv4_1_Att_PFF)
        concat4 = self.conv_block_4(concat4)

        de3 = self.upsample_conv_3(concat4)
        concat3 = SkipBlock()(de3, conv3_1_Att_PFF)
        concat3 = self.conv_block_3(concat3)

        de2 = self.upsample_conv_2(concat3)
        concat2 = SkipBlock()(de2, conv2_1_Att_PFF)
        concat2 = self.conv_block_2(concat2)

        out = self.upsample_conv_1(concat2)
        out = self.upsample_conv_0(out)
        out = self.conv_block_1(out)
        out = self.final_conv(out)
        # out = F.softmax(out, dim=1)

        return out
