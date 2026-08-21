import torch.cuda

from sen2classification.models.linear import LinearModel

#%%
lm = LinearModel.load_from_checkpoint("output/linear_embedded/version_8/checkpoints/last.ckpt",
                                      max_time=8*366,
                                      num_classes=13,
                                      embed_time=True,
                                      embedding_dim=64,
                                      map_location="cpu").to("cuda" if torch.cuda.is_available() else "cpu")

#%%
# lm.predict_timeseries("/data_hdd/force_codede/X0062_Y0047",
lm.predict_force_folder("/data_hdd/force_codede/force/FORCE/C1/L2/ard/X0061_Y0045",
                        223,
                        64,
                        time_encoding="absolute",
                        batch_size=128,
                        output_filepath="/home/max/deleteme.tif",
                        save=True
                        )

#%%

