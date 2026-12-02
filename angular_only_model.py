# angular_only_model.py
import torch
from train import ModelA_FlexibleSR


class Model_AngularOnlySR(ModelA_FlexibleSR):
    """
    Angular-Only 3D-U-Net (HR -> HR, keine räumliche Skalierung).
    Exakt identische Architektur und Parameterzahl wie ModelA_FlexibleSR
    (inkl. Skip-FiLM und geteiltem b0/DWI-Encoder), nur ohne 2x-Upsampling im Head.
    """
    def forward(self, x_dwi, x_b0, meta_ij, valid_mask_dwi, valid_mask_b0):
        B, N_max, _, D, H, W = x_dwi.shape
        B_b0, N_b0 = x_b0.shape[0], x_b0.shape[1]

        # --- 1. b0 Encoding ---
        x_b0_flat = x_b0.view(B_b0 * N_b0, 1, D, H, W)
        b0_e1 = self.enc1(self.init_conv(x_b0_flat))
        b0_e2 = self.enc2(self.down1(b0_e1))
        b0_e3 = self.enc3(self.down2(b0_e2))

        b0_feat_1 = self.masked_average(b0_e1.view(B_b0, N_b0, 16, D, H, W), valid_mask_b0)
        b0_feat_2 = self.masked_average(b0_e2.view(B_b0, N_b0, 32, D // 2, H // 2, W // 2), valid_mask_b0)
        b0_feat_3 = self.masked_average(b0_e3.view(B_b0, N_b0, 64, D // 4, H // 4, W // 4), valid_mask_b0)

        # --- 2. DWI Encoding ---
        x_dwi_flat = x_dwi.view(B * N_max, 1, D, H, W)
        e1 = self.enc1(self.init_conv(x_dwi_flat))
        e2 = self.enc2(self.down1(e1))
        e3 = self.enc3(self.down2(e2))

        # --- 3. FiLM-Modulation & Masked Averaging ---
        meta_flat = meta_ij.view(B * N_max, -1)
        gamma, beta = self.meta_mlp(meta_flat)

        u_ij = self.mod_silu((1 + gamma) * self.mod_conv1x1(e3) + beta)
        u_j_avg = self.masked_average(u_ij.view(B, N_max, 64, D // 4, H // 4, W // 4), valid_mask_dwi)
        u_fused = self.bottleneck_fuse(torch.cat([u_j_avg, b0_feat_3], dim=1))

        if self.use_skip_film:
            gamma1, beta1 = self.meta_mlp1(meta_flat)
            gamma2, beta2 = self.meta_mlp2(meta_flat)
            u1_ij = self.mod_silu((1 + gamma1) * self.mod_conv1(e1) + beta1)
            u2_ij = self.mod_silu((1 + gamma2) * self.mod_conv2(e2) + beta2)
            skip1 = self.masked_average(u1_ij.view(B, N_max, 16, D, H, W), valid_mask_dwi)
            skip2 = self.masked_average(u2_ij.view(B, N_max, 32, D // 2, H // 2, W // 2), valid_mask_dwi)
        else:
            skip1 = self.masked_average(e1.view(B, N_max, 16, D, H, W), valid_mask_dwi)
            skip2 = self.masked_average(e2.view(B, N_max, 32, D // 2, H // 2, W // 2), valid_mask_dwi)

        # --- 4. Decoder & b0-Fusion ---
        d2 = self.upsample_trilinear(u_fused)
        d2 = torch.cat([d2, b0_feat_2, skip2], dim=1)
        d2 = self.dec2(self.dec2_conv(d2))

        d1 = self.upsample_trilinear(d2)
        d1 = torch.cat([d1, b0_feat_1, skip1], dim=1)
        d1 = self.dec1(self.dec1_conv(d1))

        # --- 5. Output-Head OHNE räumliches 2x-Upsampling ---
        return self.head_conv(d1)