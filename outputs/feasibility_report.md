# NC FARS feasibility report

## Rows per year (North Carolina)

```
      crashes  deaths  people  vehicles
YEAR                                   
2015     1275    1379    3121      1949
2016     1348    1450    3168      2023
2017     1306    1412    3225      2017
2018     1321    1436    3268      2065
2019     1358    1457    3195      2069
2020     1415    1538    3330      2167
2021     1563    1693    3690      2406
2022     1501    1631    3527      2274
2023     1465    1577    3469      2253
2024     1509    1619    3546      2328
```

## Columns that change between years

### accident (91 columns in total, 13 not in every year)
- CF1: 2015-2019 (5 of 10 years)
- CF2: 2015-2019 (5 of 10 years)
- CF3: 2015-2019 (5 of 10 years)
- DRUNK_DR: 2015-2020 (6 of 10 years)
- WEATHER1: 2015-2019 (5 of 10 years)
- WEATHER2: 2015-2019 (5 of 10 years)

### person (150 columns in total, 45 not in every year)
- ALC_DET: 2015-2021 (7 of 10 years)
- DEVMOTOR: 2022-2024 (3 of 10 years)
- DEVTYPE: 2022-2024 (3 of 10 years)
- DRUGRES1: 2015-2017 (3 of 10 years)
- DRUGRES2: 2015-2017 (3 of 10 years)
- DRUGRES3: 2015-2017 (3 of 10 years)
- DRUGTST1: 2015-2017 (3 of 10 years)
- DRUGTST2: 2015-2017 (3 of 10 years)
- DRUGTST3: 2015-2017 (3 of 10 years)
- DRUG_DET: 2015-2021 (7 of 10 years)
- GVWR_FROM: 2020-2024 (5 of 10 years)
- GVWR_TO: 2020-2024 (5 of 10 years)
- HELM_MIS: 2019-2024 (6 of 10 years)
- HELM_USE: 2019-2024 (6 of 10 years)
- ICFINALBODY: 2020-2024 (5 of 10 years)
- P_SF1: 2015-2019 (5 of 10 years)
- P_SF2: 2015-2019 (5 of 10 years)
- P_SF3: 2015-2019 (5 of 10 years)
- RACE: 2015-2018 (4 of 10 years)
- VPICBODYCLASS: 2020-2024 (5 of 10 years)
- VPICMAKE: 2020-2024 (5 of 10 years)
- VPICMODEL: 2020-2024 (5 of 10 years)

### vehicle (221 columns in total, 52 not in every year)
- ACC_CONFIG: 2023-2023 (1 of 10 years)
- DR_SF1: 2015-2019 (5 of 10 years)
- DR_SF2: 2015-2019 (5 of 10 years)
- DR_SF3: 2015-2019 (5 of 10 years)
- DR_SF4: 2015-2019 (5 of 10 years)
- GVWR: 2015-2019 (5 of 10 years)
- GVWR_FROM: 2020-2024 (5 of 10 years)
- GVWR_TO: 2020-2024 (5 of 10 years)
- ICFINALBODY: 2020-2024 (5 of 10 years)
- PREV_SUS: 2015-2017 (3 of 10 years)
- PREV_SUS1: 2018-2024 (7 of 10 years)
- PREV_SUS2: 2018-2024 (7 of 10 years)
- PREV_SUS3: 2018-2024 (7 of 10 years)
- TRLR1GVWR: 2020-2024 (5 of 10 years)
- TRLR1VIN: 2016-2024 (9 of 10 years)
- TRLR2GVWR: 2020-2024 (5 of 10 years)
- TRLR2VIN: 2016-2024 (9 of 10 years)
- TRLR3GVWR: 2020-2024 (5 of 10 years)
- TRLR3VIN: 2016-2024 (9 of 10 years)
- UNDERIDE: 2015-2020 (6 of 10 years)
- UNDEROVERRIDE: 2021-2024 (4 of 10 years)
- VEH_SC1: 2015-2019 (5 of 10 years)
- VEH_SC2: 2015-2019 (5 of 10 years)
- VPICBODYCLASS: 2020-2024 (5 of 10 years)
- VPICMAKE: 2020-2024 (5 of 10 years)
- VPICMODEL: 2020-2024 (5 of 10 years)

## Known coding changes handled in the script

- REST_USE: 'none used' 7 (2015-16) became 20 (2017+); helmet codes left REST_USE in 2019. Grouped as REST_G; motorcyclists kept apart.
- AIR_BAG, ROLLOVER, BODY_TYP (pickups 30/31 became 34 in 2017), EJECTION, SEX, SPEEDREL: grouped as *_G.
- DRUNK_DR dropped from accident.csv in 2021: alcohol uses DR_DRINK from vehicle.csv.
- HELM_USE only from 2019: not used.
- RUR_URB: 2018 and 2021 show far fewer rural crashes than other years (likely boundary/coding updates); read the rural trend with care.

## Code values present only in some years (model features)

A code that appears or disappears may mean the coding manual changed; check before reading trends.

- HOUR: 99(6y, n=11)
- RUR_URB: 6(6y, n=13), 9(1y, n=5)
- FUNC_SYS: 96(6y, n=13), 98(4y, n=6), 99(2y, n=5)
- LGT_COND: 6(9y, n=34), 7(1y, n=1), 8(4y, n=7)
- WEATHER: 3(6y, n=26), 4(8y, n=28), 6(4y, n=6), 7(1y, n=1), 8(5y, n=8), 12(2y, n=5), 98(7y, n=28), 99(7y, n=14)
- MAN_COLL: 9(6y, n=10), 11(8y, n=22), 98(3y, n=4), 99(4y, n=5)
- TYP_INT: 5(2y, n=2), 6(4y, n=4), 7(5y, n=20), 10(4y, n=5), 11(2y, n=2), 98(6y, n=9), 99(2y, n=2)
- REL_ROAD: 6(7y, n=23), 7(4y, n=6), 8(9y, n=33), 10(5y, n=8), 11(4y, n=13), 12(4y, n=10), 98(2y, n=2), 99(3y, n=5)
- WRK_ZONE: 2(7y, n=22), 3(3y, n=5), 4(6y, n=11)
- COUNTY: 5(9y, n=16), 29(6y, n=8), 41(8y, n=19), 43(9y, n=19), 53(9y, n=42), 55(9y, n=39), 95(6y, n=6), 121(7y, n=18), 137(8y, n=23), 143(9y, n=20), 177(6y, n=8), 187(6y, n=16), 199(9y, n=26)
- SEX: 8(8y, n=128)
- PER_TYP: 3(9y, n=62), 4(3y, n=8), 7(2y, n=11), 8(8y, n=35), 9(8y, n=22), 10(8y, n=25), 11(2y, n=4), 12(2y, n=2), 13(1y, n=1)
- SEAT_POS: 19(5y, n=11), 28(3y, n=3), 29(4y, n=17), 38(1y, n=1), 39(1y, n=2), 49(1y, n=2), 50(8y, n=23), 52(9y, n=51), 55(5y, n=13), 98(8y, n=22)
- REST_USE: 0(2y, n=92), 5(4y, n=293), 7(2y, n=1222), 8(5y, n=20), 10(6y, n=37), 11(4y, n=19), 12(5y, n=8), 16(4y, n=35), 17(4y, n=90), 19(4y, n=448), 20(8y, n=7258), 29(3y, n=9), 97(7y, n=13), 98(7y, n=126)
- AIR_BAG: 0(2y, n=1445), 1(9y, n=4175), 2(8y, n=830), 3(5y, n=19), 7(2y, n=2), 9(8y, n=3668), 98(8y, n=301)
- EJECTION: 3(5y, n=5), 7(8y, n=143)
- BODY_TYP: 8(2y, n=4), 10(3y, n=3), 17(3y, n=4), 19(4y, n=5), 22(1y, n=2), 28(4y, n=11), 29(1y, n=1), 30(2y, n=225), 31(2y, n=671), 32(3y, n=6), 34(8y, n=3757), 39(3y, n=7), 40(5y, n=15), 48(5y, n=5), 49(8y, n=22), 51(4y, n=44), 52(8y, n=73), 55(3y, n=20), 58(2y, n=3), 60(6y, n=8), 64(2y, n=6), 65(6y, n=16), 71(2y, n=3), 72(1y, n=4), 78(6y, n=19), 79(2y, n=3), 82(9y, n=17), 84(8y, n=175), 85(6y, n=16), 88(2y, n=18), 89(7y, n=16), 93(3y, n=3), 94(2y, n=13), 95(6y, n=14), 96(4y, n=19), 97(8y, n=13), 98(8y, n=67)
- ROLLOVER: 1(7y, n=2951), 2(7y, n=392), 3(3y, n=1533), 8(3y, n=697), 9(6y, n=316)
- IMPACT1: 18(8y, n=22), 19(6y, n=13), 20(2y, n=3), 98(9y, n=226), 99(9y, n=84)
- INJ_SEV: 5(8y, n=32)
- SPEEDREL: 2(8y, n=28)