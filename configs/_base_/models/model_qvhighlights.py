_base_ = ['models']
# model settings
model = dict(
    type='R2Tuning',
    arch='internVideo-1B',
    dims=256,
    use_aux_loss=True,
    diff_model_per_layer=False,
    iter_update=True,
    use_learnable_tgt=True,
    use_dn_detr=True,
    num_queries=30,
    adapter_cfg=dict(
        type='R2Block',
        k=4,
        dropout=0.5,
        use_tef=True,
        pos_cfg=dict(type='PositionalEncoding', normalize=True, max_len=1024),
        tem_cfg=dict(
            type='TransformerDecoderLayer',
            heads=8,
            ratio=4,
            att_dropout=0.0,
            ffn_dropout=0.0,
            att_out_dropout=0.0,
            ffn_out_dropout=0.0,
            droppath=0.25,
            pre_norm=False,
            bias=True,
            norm_cfg=dict(type='LN'),
            act_cfg=dict(type='ReLU', inplace=True),
            order=('cross_att', 'self_att', 'ffn'),
            att_init_cfg=dict(type='xavier', distribution='uniform'),
            ffn_init_cfg=dict(type='kaiming'))),
    pooling_cfg=dict(type='AdaPooling'),
    loss_cfg=dict(
        type='BundleLoss',
        loss_cls=dict(type='FocalLoss', loss_weight=1.0, gamma=2.0, alpha=0.9),
        loss_reg=dict(type='L1Loss', loss_weight=1.0),
        loss_actionness=dict(type='L1Loss', loss_weight=1.0),
        loss_sal=dict(type='SampledNCELoss', loss_weight=0.1),
        loss_video_cal=dict(type='InfoNCELoss', loss_weight=0.1, temperature=0.07),
        loss_layer_cal=dict(type='InfoNCELoss', loss_weight=0.1, temperature=0.07)
    ))