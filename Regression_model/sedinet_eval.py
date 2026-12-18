
## Written by Daniel Buscombe,
## MARDA Science
## daniel@mardascience.com

##> Release v1.3 (July 2020)

###===================================================
# import libraries
from sedinet_models import *

###===================================================
def get_data_generator(df, indices, greyscale, batch_size=16):
    """
    This function generates data for a batch of images and no metric, for  # "unseen" samples
    """

    for_training = False
    images = []
    while True:
        for i in indices:
            r = df.iloc[i]
            file = r['files']

            if greyscale==True:
               im = Image.open(file).convert('LA')
            else:
               im = Image.open(file)
            im = im.resize((IM_HEIGHT, IM_HEIGHT))
            im = np.array(im) / 255.0

            if greyscale==True:
               images.append(np.expand_dims(im[:,:,0], axis=2))
            else:
               images.append(im)

            if len(images) >= batch_size:
                yield np.array(images)
                images = []
        if not for_training:
            break

###===================================================
def get_data_generator_1vars(df, indices, for_training, vars, greyscale, batch_size=16):
    """
    This function generates data for a batch of images and 1 associated metric
    """
    images, p1s = [], []
    while True:
        for i in indices:
            r = df.iloc[i]
            file, p1 = r['files'], r[vars[0]]

            if greyscale==True:
               im = Image.open(file).convert('LA')
            else:
               im = Image.open(file)
            im = im.resize((IM_HEIGHT, IM_HEIGHT))
            im = np.array(im) / 255.0

            if greyscale==True:
               images.append(np.expand_dims(im[:,:,0], axis=2))
            else:
               images.append(im)

            p1s.append(p1)
            if len(images) >= batch_size:
                yield np.array(images), [np.array(p1s)]
                images, p1s = [], []
        if not for_training:
            break

###===================================================
def estimate_categorical(vars, csvfile, res_folder, dropout,
                         numclass, greyscale, name, mode, wp):
   """
   This function uses a SediNet model for categorical prediction
   """

   ID_MAP = dict(zip(np.arange(numclass), [str(k) for k in range(numclass)]))

   ##======================================
   ## this randomly selects imagery for training and testing imagery sets
   ## while also making sure that both training and tetsing sets have
   ## at least 3 examples of each category
   test_idx, test_df = get_df(csvfile)

   # for 16GB RAM, used maximum of 1000 samples to test on
   # need to change batch gnerator into a better keras one
   valid_gen = get_data_generator_1image(test_df, test_idx, True, ID_MAP,
                vars[0], np.min((1000, len(test_idx))), greyscale, False)

   if type(wp)==list:
       weights_path = wp
   else:
       if SHALLOW is True:
          if DO_AUG is True:
              weights_path = name+"_"+mode+"_batch"+str(BATCH_SIZE)+"_im"+str(IM_HEIGHT)+\
                       "_"+str(IM_WIDTH)+"_shallow_"+vars[0]+"_"+CAT_LOSS+"_aug.hdf5"
          else:
              weights_path = name+"_"+mode+"_batch"+str(BATCH_SIZE)+"_im"+str(IM_HEIGHT)+\
                       "_"+str(IM_WIDTH)+"_shallow_"+vars[0]+"_"+CAT_LOSS+"_noaug.hdf5"
       else:
          if DO_AUG is True:
               weights_path = name+"_"+mode+"_batch"+str(BATCH_SIZE)+"_im"+str(IM_HEIGHT)+\
                       "_"+str(IM_WIDTH)+"_"+vars[0]+"_"+CAT_LOSS+"_aug.hdf5"
          else:
               weights_path = name+"_"+mode+"_batch"+str(BATCH_SIZE)+"_im"+str(IM_HEIGHT)+\
                       "_"+str(IM_WIDTH)+"_"+vars[0]+"_"+CAT_LOSS+"_noaug.hdf5"

       if not os.path.exists(weights_path):
           weights_path = res_folder + os.sep+ weights_path
           print("Using %s" % (weights_path))

   if numclass>0:
      ID_MAP = dict(zip(np.arange(numclass), [str(k) for k in range(numclass)]))


   if type(BATCH_SIZE)==list:
      SMs = [];
      for batch_size, valid_batch_size, wp in zip(BATCH_SIZE, VALID_BATCH_SIZE, weights_path):
         sm = make_cat_sedinet(ID_MAP, dropout, greyscale)
         sm.load_weights(wp)
         SMs.append(sm)

   else:
     SM = make_cat_sedinet(ID_MAP, dropout, greyscale)
     SM.load_weights(weights_path)

   if type(BATCH_SIZE)==list:
       predict_test_train_cat(test_df, None, test_idx, None, vars[0],
                         SMs, [i for i in ID_MAP.keys()], weights_path, greyscale,
                         name, DO_AUG)
   else:
       predict_test_train_cat(test_df, None, test_idx, None, vars[0],
                         SM, [i for i in ID_MAP.keys()], weights_path, greyscale,
                         name, DO_AUG)

   K.clear_session()

   ##===================================
   ## move model files and plots to the results folder
   tidy(name, res_folder)


###===================================================
def estimate_categorical_1image(vars, image, res_folder, dropout,
                         numclass, greyscale, name, mode, wp):
   """
   This function uses a SediNet model for categorical prediction on 1 image
   """
   ID_MAP = dict(zip(np.arange(numclass), [str(k) for k in range(numclass)]))

   if type(BATCH_SIZE)==list:
      SM = [];
      for batch_size, valid_batch_size, w in zip(BATCH_SIZE, VALID_BATCH_SIZE, wp):
         sm = make_cat_sedinet(ID_MAP, dropout, greyscale)
         sm.load_weights(w)
         SM.append(sm)

   else:
     SM = make_cat_sedinet(ID_MAP, dropout, greyscale)
     SM.load_weights(wp)

   if greyscale==True:
       im = Image.open(image).convert('LA')
       im = im.resize((IM_HEIGHT, IM_HEIGHT))
       im = np.array(im)[:,:,0]

   else:
       im = Image.open(image)
       im = im.resize((IM_HEIGHT, IM_HEIGHT))
       im = np.array(im)

   im = np.array(im) / 255.0

   # if greyscale==True:
   #      result = SM.predict(np.expand_dims(np.expand_dims(im, axis=2), axis=0))
   # else:
   #      result = SM.predict(np.expand_dims(im, axis=0))

   if greyscale==True:
       if type(SM) == list:
           R=[]
           for s in SM:
               R.append(s.predict(np.expand_dims(np.expand_dims(im, axis=2), axis=0)))
           result = np.median(np.hstack(R), axis=1)
           del R
       else:
           result = SM.predict(np.expand_dims(np.expand_dims(im, axis=2), axis=0))
   else:
       # result = SM.predict(np.expand_dims(im, axis=0))
       if type(SM) == list:
           R=[]
           for s in SM:
               R.append(s.predict(np.expand_dims(im, axis=0)))
           result = np.median(np.hstack(R), axis=1)
           del R
       else:
           result = SM.predict(np.expand_dims(im, axis=0))

   return np.argmax(result)

   ##sorted([np.round(r[0]) for r in result])

###===================================================
def estimate_siso_simo_1image(vars, image, greyscale,
                       dropout, numclass, scale, name, mode, res_folder, batch_size, weights_path):
    """
    This function uses a sedinet model for continuous prediction on 1 image
    """

    if type(BATCH_SIZE)==list:
       SM = [];
       for batch_size, valid_batch_size, wp in zip(BATCH_SIZE, VALID_BATCH_SIZE, weights_path):
          sm = make_sedinet_siso_simo(vars, greyscale, dropout)
          sm.load_weights(wp)
          SM.append(sm)

    else:
      SM = make_sedinet_siso_simo(vars, greyscale, dropout)


    if scale==True:
       CS = joblib.load(weights_path.replace('.hdf5','_scaler.pkl'))
    else:
       CS = []

    if type(SM) == list:
        try:
            counter = 0
            for s,wp in zip(SM, weights_path):
               exec('s.load_weights(os.getcwd()+os.sep+wp)')
            counter += 1
        except:
            counter = 0
            for s,wp in zip(SM, weights_path):
               exec('s.load_weights(wp)')
            counter += 1
    else:
        try:
            SM.load_weights(os.getcwd()+os.sep+weights_path)
        except:
            SM.load_weights(weights_path)


    if greyscale==True:
       im = Image.open(image).convert('LA')
       im = im.resize((IM_HEIGHT, IM_HEIGHT))
       im = np.array(im)[:,:,0]

    else:
       im = Image.open(file)
       im = im.resize((IM_HEIGHT, IM_HEIGHT))
       im = np.array(im)

    im = np.array(im) / 255.0

    if greyscale==True:
        if type(SM) == list:
            R=[]
            for s in SM:
                R.append(s.predict(np.expand_dims(np.expand_dims(im, axis=2), axis=0)))
            result = np.median(np.hstack(R), axis=1)
            del R
        else:
            result = SM.predict(np.expand_dims(np.expand_dims(im, axis=2), axis=0))
    else:
        # result = SM.predict(np.expand_dims(im, axis=0))
        if type(SM) == list:
            R=[]
            for s in SM:
                R.append(s.predict(np.expand_dims(im, axis=0)))
            result = np.median(np.hstack(R), axis=1)
            del R
        else:
            result = SM.predict(np.expand_dims(im, axis=0))


    result = [float(r[0]) for r in result]

    if scale==True:
       result_scaled = []
       for r, cs in zip(result, CS):
           result_scaled.append(float(cs.inverse_transform(np.array(r).reshape(1,-1))[0]))
       del result
       result = result_scaled

    if type(SM) == list:
       # files = glob(os.path.dirname(weights_path[0])+os.sep+'*.pkl') #.replace('.hdf5','_bias.pkl')
       # file = [f for f in files if '_'.join(np.asarray(BATCH_SIZE, dtype='str')) in f][0]
       # Z = joblib.load(file)
       # Z = []
       # for wp in weights_path:
       #     Z.append(joblib.load(wp.replace('.hdf5','_bias.pkl')))
       pass
    else:
       Z = joblib.load(weights_path.replace('.hdf5','_bias.pkl'))

       result_scaled = []
       for z,r in zip(Z, result):
          result_scaled.append(np.abs(np.polyval(z,r)))
       del result
       result = result_scaled

    return result


###===================================================

def estimate_siso_simo(vars, csvfile, greyscale,
                       dropout, numclass, scale, name, mode,
                       res_folder, batch_size, weights_path):
    """
    Final evaluation of the trained LDV SediNET V3 model.

    - Load the best checkpoint weights.
    - Predict without data augmentation.
    - Apply frozen training-only bias correction.
    - Save raw and corrected predictions.
    - Calculate MAE and MAPE.
    - Never modify the original training outputs.
    """

    # ==================================================
    # 1. Evaluation settings
    # ==================================================

    MM_PER_PX = 19.524588657480614

    OUTPUT_DIR = os.path.join(
        "LDV_final_evaluation", "V3"
    )

    REPORT_VARS = [
        "P5", "P10", "P16", "P50", "P84", "P90"
    ]

    # Original SediNET output order
    expected_vars = sorted(REPORT_VARS)

    if list(vars) != expected_vars:
        raise ValueError(
            f"Unexpected model output order: {vars}"
        )

    if mode != "simo" or numclass != 0:
        raise ValueError("Expected continuous SIMO model.")

    if scale:
        raise ValueError("LDV V3 requires scale=False.")

    if not greyscale:
        raise ValueError("LDV V3 requires greyscale=True.")

    if IM_HEIGHT != 512 or IM_WIDTH != 512:
        raise ValueError("Expected 512 x 512 input images.")

    if batch_size != 8 or dropout != 0.25:
        raise ValueError("Check the original V3 settings.")

    # Identify the dataset from its CSV filename
    dataset_info = {
        "LDV_train.csv": ("train", 241),
        "LDV_validation.csv": ("validation", 61),
        "LDV_test.csv": ("test", 75)
    }

    csv_name = os.path.basename(csvfile)

    if csv_name not in dataset_info:
        raise ValueError(f"Unexpected dataset: {csv_name}")

    dataset, expected_n = dataset_info[csv_name]

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    prediction_path = os.path.join(
        OUTPUT_DIR, f"{dataset}_predictions.csv"
    )

    metrics_path = os.path.join(
        OUTPUT_DIR, f"{dataset}_metrics.csv"
    )

    # Protect existing evaluation outputs
    for path in [prediction_path, metrics_path]:
        if os.path.exists(path):
            raise FileExistsError(
                f"Output already exists: {path}"
            )

    # ==================================================
    # 2. Read the dataset using original SediNET logic
    # ==================================================

    indices, df = get_df(csvfile)

    n_samples = len(df)

    if n_samples != expected_n:
        raise ValueError(
            f"Expected {expected_n} samples, "
            f"found {n_samples}"
        )

    ordered_df = df.iloc[indices].reset_index(drop=True)

    if ordered_df["files"].duplicated().any():
        raise ValueError("Duplicate image filenames.")

    print("\n====================================")
    print(f"Dataset: {dataset}")
    print(f"Number of images: {n_samples}")
    print(f"Variables: {vars}")
    print("====================================")

    # ==================================================
    # 3. Build model and load best checkpoint
    # ==================================================

    SM = make_sedinet_siso_simo(
        vars, greyscale, dropout
    )

    SM.load_weights(weights_path)

    expected_outputs = [
        v + "_output" for v in vars
    ]

    if list(SM.output_names) != expected_outputs:
        raise ValueError("Model output names do not match.")

    print(f"Loaded weights: {weights_path}")

    # ==================================================
    # 4. Load frozen bias correction
    # ==================================================

    bias_path = weights_path.replace(
        ".hdf5", "_bias.pkl"
    )

    if not os.path.isfile(bias_path):
        raise FileNotFoundError(bias_path)

    Z = np.asarray(
        joblib.load(bias_path), dtype=float
    )

    if Z.shape != (len(vars), 2):
        raise ValueError(
            f"Unexpected bias coefficient shape: {Z.shape}"
        )

    if not np.isfinite(Z).all():
        raise ValueError("Invalid bias coefficients.")

    print(f"Loaded bias: {bias_path}")

    for v, z in zip(vars, Z):
        print(
            f"{v}: slope={z[0]:.8f}, "
            f"intercept={z[1]:.8f}"
        )

    # ==================================================
    # 5. Prepare images using original SediNET generator
    # ==================================================

    CS = []

    data_gen = get_data_generator_Nvars_siso_simo(
        df,
        indices,
        False,          # for_training
        vars,
        n_samples,      # Include all samples
        greyscale,
        CS,
        False           # No data augmentation
    )

    X, labels = next(data_gen)

    y_true = np.column_stack([
        np.asarray(v).reshape(-1)
        for v in labels
    ])

    if X.shape != (n_samples, 512, 512, 1):
        raise ValueError(
            f"Unexpected input shape: {X.shape}"
        )

    if y_true.shape != (n_samples, len(vars)):
        raise ValueError("Unexpected label shape.")

    if not np.isfinite(y_true).all():
        raise ValueError("Non-finite reference labels.")

    if np.any(y_true <= 0):
        raise ValueError(
            "Reference grain sizes must be positive."
        )

    np.testing.assert_allclose(
        y_true,
        ordered_df[vars].to_numpy(dtype=float)
    )

    print(f"\nInput shape: {X.shape}")
    print(f"Label shape: {y_true.shape}")

    # ==================================================
    # 6. Generate raw predictions
    # ==================================================

    print("\nGenerating predictions...")

    raw_outputs = SM.predict(
        X,
        batch_size=8,
        verbose=1
    )

    y_raw = np.column_stack([
        np.asarray(v).reshape(-1)
        for v in raw_outputs
    ])

    if y_raw.shape != y_true.shape:
        raise ValueError(
            f"Prediction shape mismatch: {y_raw.shape}"
        )

    if not np.isfinite(y_raw).all():
        raise ValueError("Non-finite model predictions.")

    # ==================================================
    # 7. Apply original SediNET bias correction
    # ==================================================

    y_corrected = np.column_stack([
        np.abs(np.polyval(Z[j], y_raw[:, j]))
        for j in range(len(vars))
    ])

    if not np.isfinite(y_corrected).all():
        raise ValueError("Non-finite corrected predictions.")

    # ==================================================
    # 8. Save prediction table
    # ==================================================

    predictions = pd.DataFrame({
        "files": [
            os.path.relpath(f, os.getcwd())
            for f in ordered_df["files"]
        ]
    })

    for v in REPORT_VARS:

        j = vars.index(v)

        predictions[f"{v}_true_px"] = y_true[:, j]
        predictions[f"{v}_raw_px"] = y_raw[:, j]
        predictions[f"{v}_corrected_px"] = y_corrected[:, j]

        predictions[f"{v}_true_mm"] = (
            y_true[:, j] * MM_PER_PX
        )

        predictions[f"{v}_raw_mm"] = (
            y_raw[:, j] * MM_PER_PX
        )

        predictions[f"{v}_corrected_mm"] = (
            y_corrected[:, j] * MM_PER_PX
        )

    # ==================================================
    # 9. Calculate per-percentile metrics
    #    using bias-corrected predictions
    # ==================================================

    metrics = []

    for v in REPORT_VARS:

        j = vars.index(v)

        observed = y_true[:, j]
        predicted = y_corrected[:, j]

        absolute_error = np.abs(
            predicted - observed
        )

        mae_px = np.mean(absolute_error)
        mae_mm = mae_px * MM_PER_PX

        mape = 100 * np.mean(
            absolute_error / observed
        )

        metrics.append({
            "dataset": dataset,
            "variable": v,
            "N": n_samples,
            "MAE_px": mae_px,
            "MAE_mm": mae_mm,
            "MAPE_percent": mape
        })

    metrics_df = pd.DataFrame(metrics)

    # ==================================================
    # 10. Overall metrics across six percentiles
    # ==================================================

    overall = {
        "dataset": dataset,
        "variable": "Overall",
        "N": n_samples,
        "MAE_px": metrics_df["MAE_px"].mean(),
        "MAE_mm": metrics_df["MAE_mm"].mean(),
        "MAPE_percent": metrics_df["MAPE_percent"].mean()
    }

    metrics_df = pd.concat(
        [metrics_df, pd.DataFrame([overall])],
        ignore_index=True
    )

    # ==================================================
    # 11. Check percentile ordering
    # ==================================================

    order = [vars.index(v) for v in REPORT_VARS]

    raw_crossing = np.any(
        np.diff(y_raw[:, order], axis=1) < 0,
        axis=1
    )

    corrected_crossing = np.any(
        np.diff(y_corrected[:, order], axis=1) < 0,
        axis=1
    )

    print("\nPercentile crossing check:")
    print(f"Raw: {raw_crossing.sum()}/{n_samples}")
    print(
        f"Corrected: "
        f"{corrected_crossing.sum()}/{n_samples}"
    )

    # ==================================================
    # 12. Export results without overwriting old files
    # ==================================================

    predictions.to_csv(
        prediction_path,
        index=False,
        mode="x"
    )

    metrics_df.to_csv(
        metrics_path,
        index=False,
        mode="x"
    )

    print("\n========== FINAL METRICS ==========")

    print(
        metrics_df.round(4).to_string(index=False)
    )

    print("\n========== OUTPUT FILES ===========")

    print(f"Predictions: {prediction_path}")
    print(f"Metrics:     {metrics_path}")

    print("\nOriginal training outputs unchanged.")

    K.clear_session()
