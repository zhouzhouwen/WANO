"""Keys of the 29 benchmark flows, in the analysis order, and of the 15 DNS flows (no torch: analysis imports this).

A key is the name of the flow in the paper, an underscore and a description: I6_abc_switching_3d is flow I6. The
letter of a benchmark flow is its family (FAMILIES) and the number its rank by sigma1 within the family, from the
lowest. The DNS flows are DNS1 to DNS15.

The case bootstrap of the statistics draws indices into the order of FLOWS, followed by DNS_FLOWS (DNS1 ... DNS15)
where the DNS flows are pooled, so the order is part of the definition of every confidence interval of the paper.
"""
FAMILIES = {"P": "periodic or pulsating forcing", "I": "impulsive events", "T": "bulk translation",
            "S": "shear transients", "O": "onset or merger"}
FLOWS = (
    "P1_womersley_heat", "T2_eigen_lattice_jerks", "O2_mms_vortex_merger", "T3_ethier_steinman_jerks_3d",
    "S6_couette_filaments", "T4_tg_uniform_sweep", "S3_kelvin_orr_burst", "I7_burgers_stretch_episodes_3d",
    "S5_kelvin_multi_orr_2d", "S4_kelvin_liftup_jerks_3d", "S1_shear_echo_2d", "I5_pulsed_lattice_switching_2d",
    "I4_pulsed_lattice_even_control_2d", "I6_abc_switching_3d", "I3_surge_channel_heat_2d",
    "I2_couette_startstop_heat_2d", "I1_surge_pipe_heat_3d", "P4_stokes_beats", "O4_couette_startup_gust",
    "T5_tg_chirp_sweep", "T1_lamb_oseen_shuttle", "P3_internal_gravity_wave", "O1_mms_kh_rollup", "O5_mms_rb_onset",
    "O3_rotating_hills_spinup", "T6_abc_chirp_sweep_3d", "P5_burgers_breathing_3d", "P2_womersley_pipe_heat_3d",
    "S2_kelvin_liftup_3d",
)
DNS_FLOWS = (
    "DNS1_osc_heat", "DNS2_hot_spot", "DNS3_vortices_passive", "DNS4_vortex_heat_pulse", "DNS5_pulsing_shear_mode",
    "DNS6_pulsing_shear_spots", "DNS7_pulsing_offset_mode", "DNS8_systolic_shear_spots", "DNS9_pulsing_offset_spots",
    "DNS10_travelling_heat", "DNS11_jet_front", "DNS12_patch_collapse", "DNS13_heat_pulse_train", "DNS14_thermal_pair",
    "DNS15_counterflow_heat",
)
ALL_FLOWS = FLOWS + DNS_FLOWS


def short(key: str) -> str:
    """The name in tables and figures: the key up to its first underscore (I6_abc_switching_3d: I6, DNS2_hot_spot:
    DNS2)."""
    return key.split("_")[0]


def family(key: str) -> str | None:
    """The family of a benchmark flow, from the letter of its key (None for any other flow)."""
    return FAMILIES[key[0]] if key in FLOWS else None


def by_family(keys=FLOWS) -> list[str]:
    """Benchmark flow keys in the order of the paper's tables: by family (the order of FAMILIES), then by number."""
    return sorted(keys, key=lambda k: (list(FAMILIES).index(k[0]), int(short(k)[1:])))
