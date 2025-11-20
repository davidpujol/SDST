_base_ = [
    '../_base_/models/model_charades_tacos.py', '../_base_/datasets/tacos.py',
    '../_base_/schedules/default_np.py', '../_base_/runtime.py'
]
# runtime settings
stages = dict(
    epochs=150, 
    optimizer=dict(lr=1e-4),
    lr_schedule=dict(step=[50]),
    validation=dict(nms_cfg=dict(_delete_=True, type='linear')))
