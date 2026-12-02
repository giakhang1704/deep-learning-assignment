# G0: artifact prevalence by class (all images, n=25331)

**Decision: SKEW** (non-overlapping head/tail CI for: vignetting, hair+ruler, ink)

## Tests
  artifact      chi2  dof  p_value  head_rate  tail_rate  head_tail_CI_overlap
vignetting 2068.2480    7      0.0     0.3121     0.5033                 False
hair+ruler  439.4228    7      0.0     0.7734     0.6834                 False
       ink   49.4880    7      0.0     0.0383     0.0171                 False

## By frequency group
 group   artifact     k     n   rate  ci_lo  ci_hi
  head hair+ruler 13455 17397 0.7734 0.7671 0.7796
  head        ink   666 17397 0.0383 0.0355 0.0412
  head vignetting  5427 17391 0.3121 0.3052 0.3190
medium hair+ruler  4060  5947 0.6827 0.6708 0.6944
medium        ink   301  5947 0.0506 0.0453 0.0565
medium vignetting  3096  5945 0.5208 0.5081 0.5335
  tail hair+ruler  1358  1987 0.6834 0.6627 0.7035
  tail        ink    34  1987 0.0171 0.0123 0.0238
  tail vignetting  1000  1987 0.5033 0.4813 0.5252

## By class
label_name   artifact     k     n   rate  ci_lo  ci_hi
       MEL hair+ruler  3250  4522 0.7187 0.7054 0.7316
       MEL        ink   167  4522 0.0369 0.0318 0.0428
       MEL vignetting  2267  4519 0.5017 0.4871 0.5162
        NV hair+ruler 10205 12875 0.7926 0.7855 0.7995
        NV        ink   499 12875 0.0388 0.0356 0.0422
        NV vignetting  3160 12872 0.2455 0.2381 0.2530
       BCC hair+ruler  2108  3323 0.6344 0.6178 0.6506
       BCC        ink   158  3323 0.0475 0.0408 0.0553
       BCC vignetting  1869  3322 0.5626 0.5457 0.5794
        AK hair+ruler   574   867 0.6621 0.6299 0.6928
        AK        ink    14   867 0.0161 0.0096 0.0269
        AK vignetting   531   867 0.6125 0.5796 0.6443
       BKL hair+ruler  1952  2624 0.7439 0.7269 0.7602
       BKL        ink   143  2624 0.0545 0.0464 0.0639
       BKL vignetting  1227  2623 0.4678 0.4488 0.4869
        DF hair+ruler   177   239 0.7406 0.6815 0.7920
        DF        ink     6   239 0.0251 0.0116 0.0537
        DF vignetting    97   239 0.4059 0.3456 0.4691
      VASC hair+ruler   192   253 0.7589 0.7026 0.8075
      VASC        ink     2   253 0.0079 0.0022 0.0284
      VASC vignetting    73   253 0.2885 0.2362 0.3472
       SCC hair+ruler   415   628 0.6608 0.6229 0.6968
       SCC        ink    12   628 0.0191 0.0110 0.0331
       SCC vignetting   299   628 0.4761 0.4373 0.5152

## By source
 source   artifact    k     n   rate  ci_lo  ci_hi
    BCN vignetting 6961 12410 0.5609 0.5522 0.5696
    BCN hair+ruler 8686 12413 0.6998 0.6916 0.7078
    BCN        ink  440 12413 0.0354 0.0323 0.0388
    HAM vignetting 1006 10015 0.1004 0.0947 0.1065
    HAM hair+ruler 7731 10015 0.7719 0.7636 0.7801
    HAM        ink   52 10015 0.0052 0.0040 0.0068
    MSK vignetting  752   814 0.9238 0.9036 0.9401
    MSK hair+ruler  812   819 0.9915 0.9825 0.9959
    MSK        ink  339   819 0.4139 0.3807 0.4480
unknown vignetting  804  2084 0.3858 0.3651 0.4069
unknown hair+ruler 1644  2084 0.7889 0.7708 0.8059
unknown        ink  170  2084 0.0816 0.0706 0.0941