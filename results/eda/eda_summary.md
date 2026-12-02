# EDA summary

## Class counts
            count  fraction   group  imbalance_vs_max
label_name                                           
MEL          4522    0.1785    head              2.85
NV          12875    0.5083    head              1.00
BCC          3323    0.1312  medium              3.87
AK            867    0.0342    tail             14.85
BKL          2624    0.1036  medium              4.91
DF            239    0.0094    tail             53.87
VASC          253    0.0100    tail             50.89
SCC           628    0.0248    tail             20.50

## Class x source (row-normalised) - is a class tied to one source?
source        BCN    HAM    MSK  unknown
label_name                              
MEL         0.632  0.246  0.048    0.075
NV          0.327  0.521  0.032    0.120
BCC         0.845  0.155  0.000    0.000
AK          0.850  0.150  0.000    0.000
BKL         0.434  0.419  0.072    0.075
DF          0.519  0.481  0.000    0.000
VASC        0.439  0.561  0.000    0.000
SCC         0.686  0.314  0.000    0.000

## Class x split
split       test  train   val
label_name                   
MEL          656   3187   679
NV          1987   8949  1939
BCC          440   2318   565
AK           161    587   119
BKL          374   1863   387
DF            44    151    44
VASC          42    170    41
SCC           76    455    97

## Lesion ids
                                0
images                  25331.000
with_lesion_id          23247.000
missing_lesion_id        2084.000
unique_lesions          11847.000
images_per_lesion_mean      1.962
images_per_lesion_max      31.000
lesions_with_>1_image    5059.000
groups_after_dedup      13916.000

missing lesion_id by source:
          sum  count
source              
BCN         0  12413
HAM         0  10015
MSK         0    819
unknown  2084   2084

## Top original sizes by source (size is a proxy for device/source)
source       BCN    HAM  MSK  unknown
orig_size                            
1024x1024  12413      0    0        1
600x450        0  10015    0        0
1024x680       0      0  676      445
1024x768       0      0    0      774
1024x682       0      0   15      158
1024x685       0      0  125       31
1024x764       0      0    0       81
1024x681       0      0    0       78
767x576        0      0    0       68
1024x679       0      0    0       68
919x802        0      0    0       54
1024x683       0      0    0       40
1024x684       0      0    0       36
1024x677       0      0    0       33
1022x767       0      0    0       22

## Near-duplicates
pairs <= max_dist: 7378
duplicates: 420
duplicates with DIFFERENT labels (label noise?): 3

