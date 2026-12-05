"""PRC2 / Polycomb-target and cancer-testis gene sets (copied from derepression_XDP_v2.ipynb, cell 41)."""

_CT_ANTIGENS = [
    # CT45
    "CT45A1", "CT45A2", "CT45A3", "CT45A4", "CT45A5", "CT45A6", "CT45A7",
    # MAGE-A
    "MAGEA1", "MAGEA2", "MAGEA2B", "MAGEA3", "MAGEA4", "MAGEA6",
    "MAGEA9", "MAGEA9B", "MAGEA10", "MAGEA11", "MAGEA12",
    # MAGE-B/C
    "MAGEB1", "MAGEB2", "MAGEB3", "MAGEB4", "MAGEB6",
    "MAGEC1", "MAGEC2", "MAGEC3",
    # GAGE
    "GAGE1", "GAGE2A", "GAGE2B", "GAGE2C", "GAGE2D", "GAGE2E", "GAGE12I",
    # SSX
    "SSX1", "SSX2", "SSX4", "SSX4B", "SSX5",
    # NY-ESO-1 / CTAG
    "CTAG1A", "CTAG1B", "CTAG2",
    # PAGE
    "PAGE1", "PAGE2", "PAGE2B", "PAGE3", "PAGE4", "PAGE5",
    # XAGE
    "XAGE1A", "XAGE1B", "XAGE2", "XAGE3",
    # SPANX
    "SPANXA1", "SPANXA2", "SPANXB1", "SPANXB2", "SPANXC", "SPANXD",
    # RFPL
    "RFPL1", "RFPL2", "RFPL3", "RFPL4A", "RFPL4AL1",
    # DUX
    "DUX4", "DUX4L1", "DUXA",
    # other
    "PRAME", "NXF2", "HORMAD1", "HORMAD2", "DAZL",
    "BRDT", "DDX43", "OIP5", "CTCFL", "FATE1",
    "RNF133", "RNF148", "HSFY1", "HSFY2",
]

prc2_genes = {
    "supp_table_3_PRC2_paper": [
        'POU4F2', 'TWIST1', 'ALDH1A2', 'IRX5', 'CALCR', 'CDKN2A', 'SKOR1', 'PITX2',
        'HOXC8', 'WT1', 'SFMBT2', 'POU4F1', 'TAL1', 'PNMT', 'DSP', 'CDHR1', 'SPP1',
        'HOXD8', 'NKX6-1', 'HOXC4', 'RIPK4', 'LECT1', 'PYGL', 'DMRT3', 'TFAP2C',
        'FST', 'GPR101', 'RUNX3', 'ONECUT2', 'BARX1', 'AMN', 'TMEM30B', 'IRX3',
        'CCND1', 'IRX2', 'S100A10', 'FAM196B', 'LGALS3', 'SIX6', 'TBX2', 'CD44',
        'ASB4', 'SCARF2', 'VGLL2', 'BNC2', 'LYPD1', 'GATA3', 'OTOF', 'HOXD10',
        'HOXA9', 'HOXC10', 'SLC6A5', 'LBX1', 'HOXA5', 'TBX20', 'HAND2', 'HOXD9',
        'HOXB7', 'HOXB8', 'MNX1', 'DMRTA2', 'FOXF1', 'SIM2', 'GATA6', 'SIX2',
        'LUM', 'GATA2', 'PMAIP1', 'HOXA10', 'BHLHE22', 'FOXD1', 'PITX1', 'PAX1',
        'HMX1', 'TBX3', 'FOXA1', 'EBF3', 'HOXB13', 'EN1', 'HOXD13', 'LHX5',
        'HOXA7', 'HOXC5', 'NEUROD1', 'TFAP2A', 'HOXB5', 'SHOX2', 'TFAP2B',
        'NEUROD2', 'TLX1', 'TNNT2', 'SULT1A1', 'VAX2', 'HOXD11', 'CDKN1A',
        'NEUROG2', 'EOMES', 'PLIN4', 'TPBG', 'SSTR3', 'DLK1', 'PRDM8', 'HOXA4',
        'NRN1', 'VSX2', 'GFI1', 'ADCYAP1', 'LHX1', 'NKX3-1', 'LHX9', 'ZIC2',
        'MATN2', 'HOXB3', 'KRT1', 'IGFBP3', 'FBN1', 'OVGP1', 'CDKN2B', 'HOXB2',
        'HEYL', 'GSTA3', 'NKX2-5', 'TSHZ2', 'FOXD2', 'ALDOC', 'HMGCS2', 'DLX4',
        'SIX1', 'GRP', 'COL23A1', 'CIRBP', 'HOXB6', 'LMX1B', 'CBX4', 'RPRM',
        'PAX3', 'MFSD4', 'GPR50', 'SFRP2', 'ISLR', 'ASB5', 'MYCL1', 'SDC1',
        'GATA4', 'BEND5', 'FXYD7', 'FOXL2', 'ONECUT1', 'DAB1', 'ZFAND4', 'RPP25',
        'CLDN3', 'SLC6A7', 'COLEC11', 'S100A8', 'COL6A2', 'CYBRD1', 'MMD',
        'GNA13', 'ALX1', 'NTF3', 'GRHL1', 'HOXA3', 'FHOD3', 'GREB1L', 'PAMR1',
        'CPA6', 'DMRT2', 'CPNE6', 'BID', 'C1QTNF1', 'KAZALD1', 'HOXD3', 'SLCO4A1',
        'S100A9', 'MYO5B', 'ANXA1', 'ACY3', 'SH2B2',
    ],  # mouse-specific IDs removed (RIK, GM*, ZFP644, TRP53I11, SERPINA3N, CES1D, ALDH1A7, etc.)

    "death_promoting_silenced_by_prc2": ["PMAIP1", "BID", "CDKN2A", "CDKN2B", "CCND1", "WT1", "IGFBP3", "TP73", "CDKN1A"],
    "msn_identity_genes_downregulated": ["DRD1", "DRD2", "ADORA2A", "PDE10A", "ARPP21", "RGS9", "FOXP1", "RXRG", "BCL11B", "GPR6", "KCND2", "PPP1R1B"],
    "purkinje_cell_genes_lost":         ["CALB1", "PCP2", "PVALB", "RORA", "FXN", "EBF3", "LHX1", "LHX5"],
    "hox":           ["HOXA3", "HOXA4", "HOXA5", "HOXA7", "HOXA9", "HOXA10", "HOXB2", "HOXB3", "HOXB5", "HOXB6", "HOXB7", "HOXB8", "HOXB13", "HOXC4", "HOXC5", "HOXC8", "HOXC10", "HOXD3", "HOXD8", "HOXD9", "HOXD10", "HOXD11", "HOXD13"],
    "t_box":         ["EOMES", "TBX2", "TBX3", "TBX20"],
    "gata":          ["GATA2", "GATA3", "GATA4", "GATA6"],
    "cardiac":       ["NKX2-5", "HAND2", "TWIST1", "TNNT2"],
    "neuronal":      ["NEUROD1", "NEUROD2", "NEUROG2", "NRN1"],
    "lim":           ["LHX1", "LHX5", "LHX9"],
    "forkhead":      ["FOXA1", "FOXD1", "FOXD2", "FOXL2", "FOXL2OS"],
    "other_tfs":     ["ZIC2", "EN1", "ONECUT1", "BARX1", "SFMBT2", "BHLHE22", "DLX4", "EBF3", "FOXF1", "GRHL1", "IRX2", "IRX3", "IRX5", "LBX1", "LMX1B", "NKX3-1", "NKX6-1", "PAX1", "PAX3", "PAX6", "SHOX2", "SIX1", "SIX2", "SIX6", "TLX1", "CBX4", "DMRT2", "DMRT3", "DMRTA2", "VSX2", "MNX1", "TFAP2A", "MYCL1", "HEYL", "DAB1"],
    "non_tf_upregulated": ["SFRP2", "DLK1", "NTF3", "FBN1", "MATN2", "COL6A2", "COL23A1", "C1QTNF1", "COLEC11", "ISLR", "TPBG", "SDC1", "SH2B2", "GNA13", "RGNEF", "DAB1", "SSTR3", "RIPK4", "PLIN4", "CIRBP", "HEYL", "GRP", "PYGL", "ALDOC", "GSTA3", "S100A8", "S100A10", "SLC6A7", "SLCO4A1", "MFSD4", "CLDN3", "TMEM30B", "AMN", "CPA6", "DSP", "CYBRD1", "KAZALD1", "MMD", "ACY3", "GALNTL1", "SERPINB1", "SERPINA3"],
    "ct_antigens_all": _CT_ANTIGENS,
}
