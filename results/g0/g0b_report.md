# G0b: shortcut probe (no lesion information)

            probe  macro_f1  balanced_acc  recall_head  recall_medium  recall_tail                                macro_f1_ci
   artifacts+size    0.1999        0.2159       0.3747         0.2904       0.0992 [0.18303567023063383, 0.21415846649966164]
   artifacts_only    0.1854        0.1903       0.4430         0.1586       0.0797 [0.17033925075250234, 0.20104423282306846]
        size_only    0.0672        0.2064       0.0453         0.0816       0.3494 [0.061079466889485186, 0.0747097337833456]
chance_stratified    0.1254        0.1258       0.3415         0.1194       0.0211                                       None
   chance_uniform    0.0370        0.1250       0.5000         0.0000       0.0000                                       None

Interpretation: compare macro-F1 / tail recall of the probes with chance. 'artifacts_only' isolates artifacts; 'size_only' isolates source/device.
