_base_ = 'datasets'
# dataset settings
dataset_type = 'Grounding'
data_root = '/data/qvhighlights/'  
data = dict(
    train=dict(
        type='RepeatDataset',
        times=4,
        dataset=dict(
            type=dataset_type,
            label_path=data_root + 'qvhighlights_train.jsonl',
            video_path=data_root + 'frames_224_0.5fps',
            cache_path=data_root + 'vid_feats',   
            query_path=data_root + 'txt_feats',
            use_cache=True,
            min_video_len=5,
            fps=0.5,
            unit=2),
        loader=dict(batch_size=32, num_workers=4, pin_memory=True, shuffle=True)),
    val=dict(
        type=dataset_type,
        label_path=data_root + 'qvhighlights_val.jsonl',
        video_path=data_root + 'frames_224_0.5fps',
        cache_path=data_root + 'vid_feats',   
        query_path=data_root + 'txt_feats',
        use_cache=True,
        fps=0.5,
        unit=2,
        loader=dict(batch_size=1, num_workers=4, pin_memory=True, shuffle=False)),
    test=dict(
        type=dataset_type,
        label_path=data_root + 'qvhighlights_val.jsonl',    # Change this for qvhighlights_test.jsonl to dump the test set results
        video_path=data_root + 'frames_224_0.5fps',
        cache_path=data_root + 'vid_feats',    
        query_path=data_root + 'txt_feats',
        use_cache=True,
        fps=0.5,
        unit=2,
        loader=dict(batch_size=1, num_workers=4, pin_memory=True, shuffle=False)))
