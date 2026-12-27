from . import box
from . import calibration 
from . import grid_utils as gutl
from . import constants  as const
from .profiles import afgl_profiles
import jax
import jax.numpy as jnp
import numpy as np
from datetime import datetime, timezone
import gc

class Atmosphere:
    """
    A 3D atmospheric simulation box that models turbulent fluctuations
    of physical fields (e.g., temperature, water vapor density) over a
    rectangular grid.

    The atmosphere is initialized from standardized weather profiles
    (see :mod:`profiles`), agnostic of their origin, and optionally
    recalibrated against the mean and standard deviation of the
    temperature and precipitable water vapour measured at the site.  Each atmospheric component is stored as a
    :class:`box.Box` instance whose fluctuations are drawn from a
    user-supplied power spectrum and rescaled by a height-dependent
    profile derived from the input profiles.

    Parameters
    ----------
    nside_grid : list of int, optional
        Number of grid cells along each axis [Nx, Ny, Nz].
        Defaults to [256, 256, 128].
    box_length_in_m : list of float, optional
        Physical size of the simulation box in metres along each
        axis [Lx, Ly, Lz].  Defaults to [20000.0, 20000.0, 10000.0].
    site_altitude : float, optional
        Altitude of the observing site above sea level in metres.
        Defaults to 0.0.
    site_coordinates : list of float, optional
        Geographic coordinates of the site as [longitude, latitude]
        in degrees. Defaults to [0.0, 0.0].
    time_utc : datetime, optional
        UTC timestamp of the simulation epoch.
        Defaults to 2023-09-01 00:00 UTC.
    profiles : dict or str
        Weather profiles, independent of their source (see
        :mod:`profiles`).  Either a dict of measured profiles
        supplied by the user, or the name of a supported AFGL
        reference atmosphere (``'tropical'``,
        ``'midlatitude_summer'``, ``'midlatitude_winter'``,
        ``'subarctic_summer'``, ``'subarctic_winter'`` or
        ``'us_standard'``), which is loaded with
        :func:`profiles.afgl_profiles`.
        A dict holds 1-D arrays on a common altitude axis, with keys:

        - ``'z'``                - altitude above sea level (m)
        - ``'temperature'``      - temperature (K)
        - ``'pressure'``         - pressure (Pa)
        - ``'specific_humidity'``- specific humidity (kg kg⁻¹)
        - ``'temperature_std'``  - optional RMS temperature
          fluctuation (K)
        - ``'specific_humidity_std'`` - optional RMS specific-humidity
          fluctuation (kg kg⁻¹)
    temperature_mean : float, optional
        Mean temperature at the site (K).  If given, the temperature
        profile is rescaled to match it at the lowest grid level.
    temperature_std : float, optional
        Standard deviation of the temperature at the site (K).  If
        given, the temperature fluctuation profile is rescaled to
        match it at the lowest grid level.
    pwv_mean : float, optional
        Mean precipitable water vapour at the site (mm).  If given,
        the specific-humidity profile is rescaled to match it.
    pwv_std : float, optional
        Standard deviation of the precipitable water vapour at the
        site (mm).  If given, generated water-vapour fluctuations
        are rescaled to match it.

        Site statistics that are not provided are not calibrated
        against (see :class:`calibration.AtmosphereCalibrator`).
    cloud_profiles : dict, optional
        Cloud profile dictionary with 1-D arrays on a common altitude
        axis: ``'z'`` (altitude above sea level, m),
        ``'cloud_cover_ratio'`` (dimensionless), and at least one of
        ``'specific_ice_water'`` or ``'specific_liquid_water'``
        (kg kg⁻¹). Unlike ``profiles``, this argument does not accept a
        profile name string. Provided profiles are interpolated onto the
        simulation altitude grid.

    Attributes
    ----------
    N : jnp.ndarray
        Grid dimensions [Nx, Ny, Nz].
    Lbox : jnp.ndarray
        Box dimensions in metres [Lx, Ly, Lz].
    site_altitude : float
        Site altitude in metres.
    session_time : tuple
        UTC timestamp of the simulation (stored as a one-element
        tuple due to trailing comma assignment).
    site_coordinates : jnp.ndarray
        Site [longitude, latitude] in degrees.
    grid_wsp : gutl.GridWorkspace
        Grid workspace providing coordinate axes, wavenumber grids,
        and interpolation helpers.
    z : jnp.ndarray
        Altitude axis of the grid above sea level (m), the same as
        ``grid_wsp.grid_axis(axis=2, altitude_axis=True)``.  All
        profiles and the mean-profile dictionaries are defined on it.
    atm_calibrator : calibration.AtmosphereCalibrator
        Calibrator that interpolates the input profiles onto ``z``
        and, when site statistics are provided, recalibrates them.
    component_names : list of str
        Ordered list of registered component names.
    components : dict
        Mapping from component name to its :class:`box.Box` instance.
    component_mean : dict
        Mapping from component name to its mean-profile dictionary
        ``{'h': heights, 'f': mean_values}``.
    """

    def __init__(self, 
                 nside_grid: list = [256, 256, 128], 
                 box_length_in_m: list = [20000.0, 20000.0, 10000.0],
                 site_altitude: float = 0.0,
                 site_coordinates: list = [0.0, 0.0],
                 time_utc: type[datetime] = datetime(2023, 9, 1, 0, 0, tzinfo=timezone.utc),
                 profiles: dict | str = None,
                 temperature_mean: float = None,
                 temperature_std: float = None,
                 pwv_mean: float = None,
                 pwv_std: float = None,
                 cloud_profiles: dict = None
        ) -> None:
        self.N                = jnp.array(nside_grid)
        self.Lbox             = jnp.array(box_length_in_m)
        self.site_altitude    = site_altitude
        self.session_time     = time_utc,
        self.site_coordinates = jnp.array(site_coordinates)
        self.grid_wsp         = gutl.GridWorkspace(
                                                N=self.N, 
                                                Lbox=self.Lbox, 
                                                site_altitude=self.site_altitude
                                                )
        
        self.z                = self.grid_wsp.grid_axis(axis=2, altitude_axis=True)
        
        if isinstance(profiles, str):
            profiles = afgl_profiles(profiles)
        
        self.atm_calibrator   = calibration.AtmosphereCalibrator(
                                                z_grid=self.z,
                                                profiles=profiles,
                                                temperature_mean=temperature_mean,
                                                temperature_std=temperature_std,
                                                pwv_mean=pwv_mean,
                                                pwv_std=pwv_std,
                                                cloud_profiles=cloud_profiles,
                                                )
        
        self.component_names         = []
        self.cloud_component_names = []
        self.components              = {}
        self.component_mean          = {}
        self.derived_cubes           = {}

    def _add_component(
        self,
        field_name: str,
        field_unit: str,
        pspec: dict,
        zscale: dict,
        seed: int,
        mean: dict = None,
        nsub: int = 1024**3
    ) -> None:
        
        """
        Register a new turbulent field component in the atmosphere.

        Instantiates a :class:`box.Box` for the requested field and
        records its mean profile so that callers can later add the mean
        to the generated fluctuation field.

        Parameters
        ----------
        field_name : str
            Human-readable name used as the dictionary key
            (e.g. ``'temperature'``, ``'water vapor'``).
        field_unit : str
            Physical unit of the field (e.g. ``'K'``, ``'kg / m^3'``).
        pspec : dict
            Isotropic power spectrum with keys:

            - ``'k'``    - wavenumber array (rad m⁻¹)
            - ``'pofk'`` - power at each wavenumber
        zscale : dict
            Height-dependent RMS scaling profile with keys:

            - ``'h'`` - height array (m)
            - ``'f'`` - amplitude scaling at each height
        seed : int
            Master random seed passed to the parallel RNG stream.
        mean : dict, optional
            Mean vertical profile with keys:

            - ``'h'`` - height array (m)
            - ``'f'`` - mean field value at each height

            Defaults to ``None`` (zero mean).
        nsub : int, optional
            Maximum random block length, capped at ``2**20``. Defaults to
            ``1024**3``.
        """
        
        self.component_names.append(field_name)
        self.components[field_name] = box.Box(
                                        grid_wsp=self.grid_wsp,
                                        field_name=field_name,
                                        field_unit=field_unit,
                                        spectrum=pspec,
                                        zscaling=zscale,
                                        seed=seed,
                                        nsub=nsub,                               
                                    )
        self.component_mean[field_name] = mean

    
    def add_temperature(self,
                        power_spec: dict, 
                        seed: int = 13579, 
                        ) -> None :
        """
        Add a turbulent temperature component to the atmosphere.

        The height-dependent RMS amplitude and mean profile are taken
        from the calibrated :attr:`atm_calibrator`:

        - Fluctuation scaling: ``atm_calibrator.temp_fluctuation_profile``
        - Mean profile:        ``atm_calibrator.temperature_profile``

        Parameters
        ----------
        power_spec : dict
            Isotropic power spectrum with keys:

            - ``'k'``    - wavenumber array (rad m⁻¹)
            - ``'pofk'`` - power at each wavenumber
        seed : int, optional
            Master random seed for the temperature RNG stream.
            Defaults to 13579.
        """
        self._add_component(
            field_name='temperature',
            field_unit='K',
            pspec=power_spec,
            zscale={'h': self.z, 'f':self.atm_calibrator.temp_fluctuation_profile},
            seed=seed,
            mean= {'h': self.z, 'f': self.atm_calibrator.temperature_profile},
        )
        
    def add_watervapor(self,
                       power_spec:dict,
                       seed: int = 24680,
                       ) -> None :
        """
        Add a turbulent water-vapor density component to the atmosphere.

        The input specific-humidity profiles are converted to water-vapor
        mass density (kg m⁻³) via the factor
        ``atm_calibrator.q2rho_h2o = p / (R_dry · T_virtual)``:

        - Fluctuation scaling: ``atm_calibrator.spec_humidity_fluctuation_profile * q2rho_h2o``
        - Mean profile:        ``atm_calibrator.spec_humidity_profile * q2rho_h2o``

        Parameters
        ----------
        power_spec : dict
            Isotropic power spectrum with keys:

            - ``'k'``    - wavenumber array (rad m⁻¹)
            - ``'pofk'`` - power at each wavenumber
        seed : int, optional
            Master random seed for the water-vapor RNG stream.
            Defaults to 24680.
        """
        self._add_component(
            field_name='water vapor',
            field_unit='kg / m^3',
            pspec=power_spec,
            zscale={'h': self.z, 'f':self.atm_calibrator.spec_humidity_fluctuation_profile*self.atm_calibrator.q2rho_h2o},
            seed=seed,
            mean= {'h': self.z, 'f': self.atm_calibrator.spec_humidity_profile*self.atm_calibrator.q2rho_h2o},
        )
        
    def add_cloud(self,
                power_spec: dict, 
                seed: int = 246803, 
                ) -> None :
        """
        Add turbulent cloud components (ice and liquid water) to the atmosphere.
        This initializes a standardized base fluctuation field.
        """
        z_array = self.z
        
        # 1. Add the underlying standardized fluctuation field
        self._add_component(
            field_name='cloud fluctuations',
            field_unit='unitless',
            pspec=power_spec,
            zscale={'h': z_array, 'f': jnp.ones_like(z_array)}, # Note: parameter is zscale here, mapped to zscaling inside _add_component
            seed=seed,
            mean={'h': z_array, 'f': jnp.zeros_like(z_array)},
        )
        
        # 2. Register the derived component names so generate_realization recognizes them
        for name in ['cloud', 'ice water', 'liquid water']:
            if name not in self.component_names:
                self.component_names.append(name)


    def _derive_cloud_cubes(self):
        """
        Derives the 3D cloud mask, ice cube, and liquid cube from the 
        base cloud fluctuations and ERA5 1D profiles.
        """
        if 'cloud fluctuations' not in self.components:
            return

        # Extract base fluctuations and 1D profiles from calibrator
        fluctuations_cloud = self.components['cloud fluctuations'].field
        cc_interp = self.atm_calibrator.cloud_cover_profile
        
        nz = fluctuations_cloud.shape[2]

        # Flatten spatial dims: (nz, nx * ny)
        fluct_flat = jnp.transpose(fluctuations_cloud, (2, 0, 1)).reshape(nz, -1)
        q_targets = jnp.clip(1.0 - cc_interp, 0.0, 1.0)

        # Vectorized quantile thresholding
        layer_thresholds = jax.vmap(jnp.quantile)(fluct_flat, q_targets)

        thresholds_3d = layer_thresholds.reshape(1, 1, nz)
        cc_3d = cc_interp.reshape(1, 1, nz)

        # Create binary mask
        cloud_mask = jnp.where(cc_3d > 0.0, fluctuations_cloud >= thresholds_3d, 0).astype(jnp.int8)
        self.derived_cubes['cloud'] = cloud_mask

        # Process Ice Cube
        if self.atm_calibrator.ice_water_profile is not None:
            ice_interp = self.atm_calibrator.ice_water_profile
            ice_ratio_1d = jnp.where(cc_interp > 0.0, ice_interp / cc_interp, 0.0)
            self.derived_cubes['ice water'] = cloud_mask * ice_ratio_1d.reshape(1, 1, -1)

        # Process Liquid Cube
        if self.atm_calibrator.liquid_water_profile is not None:
            liquid_interp = self.atm_calibrator.liquid_water_profile
            liquid_ratio_1d = jnp.where(cc_interp > 0.0, liquid_interp / cc_interp, 0.0)
            self.derived_cubes['liquid water'] = cloud_mask * liquid_ratio_1d.reshape(1, 1, -1)


    def generate_realization(
        self,
        time_step: int = 0,
        component_name: str = None
    ) -> None:
        
        """
        Generate a random-field realization for one or all components.

        This calls :meth:`box.Box.generate_field_realization` for the
        requested component(s).  If a water-vapor component is
        (re-)generated, :meth:`calibration.AtmosphereCalibrator.calibrate_pwv`
        is called automatically to rescale the field so that the
        standard deviation of its column-integrated PWV matches
        ``pwv_std``, if provided.

        Parameters
        ----------
        time_step : int, optional
            Index that seeds the RNG sub-stream, allowing deterministic
            time-ordered realizations.  Defaults to 0.
        component_name : str, optional
            Name of the specific component to generate
            (e.g. ``'temperature'``, ``'water vapor'``).  If ``None``
            or not found in :attr:`component_names`, all registered
            components are generated.  Defaults to ``None``.
        """
        if component_name in self.component_names:
            self.components[component_name].generate_field_fluctuations(time_step=int(time_step))
            if component_name == 'water vapor': self.atm_calibrator.calibrate_pwv(self.z, self.components[component_name])
        else:
            for component in self.components.values():
                component.generate_field_fluctuations(time_step=int(time_step))
                if component.field_name == 'water vapor': self.atm_calibrator.calibrate_pwv(self.z, component)
