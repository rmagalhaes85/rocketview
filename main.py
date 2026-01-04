from pprint import pprint
from dataclasses import dataclass
from functools import reduce
import astropy.units as u
from astropy.coordinates import (
    EarthLocation,
    AltAz,
    ITRS,
    CartesianRepresentation,
)
from astropy.time import Time
import numpy as np
import argparse
import re
import json

@dataclass
class ReportEntry:
    time: str
    distance: u.km
    az: u.deg
    alt: u.deg
    binoc_visible: bool
    naked_eye_visible: bool


def get_earth_location_from_gmaps_gps(gps_loc: str, height: float = 1) -> EarthLocation:
    lat, lon = map(lambda x: float(x), gps_loc.split(","))
    return EarthLocation(
        lat=lat * u.deg,
        lon=lon * u.deg,
        height=height * u.m,
    )

def to_dms_str(ang):
    dms=ang.dms
    return f"{dms[0]:.0f}d{abs(dms[1]):.0f}m{abs(dms[2]):.0f}s"

def enu_to_altaz_cartesian(east, north, up) -> CartesianRepresentation:
    return CartesianRepresentation(
        x=north * u.km,
        y=east * u.km,
        z=up * u.km,
    )


def compute(launchsite_gmaps=None):
    # Posições do foguete estimadas a partir do mapa das distâncias e da representação dos
    # eventos durante a ascenção, disponíveis no Press Kit. Usando como coordenadas o
    # plano tangente local. Valores em forma de tuplas contendo:
    # - momento do evento, em HH:MM:SS
    # - deslocamento no sentido leste, em quilômetros
    # - deslocamento no sentido norte, em quilômetros
    # - deslocamento para cima, em quilômetros
    inclination = 40
    sin_incl = np.sin(inclination * u.deg)
    cos_incl = np.cos(inclination * u.deg)
    rocket_times_positions = [
        ("0s", 0., 0., 0.), # lançamento
        ("40s", 212.72 * cos_incl, 212.72 * sin_incl, 37.5),
        ("66s", 495.53 * cos_incl, 495.53 * sin_incl, 50.), # max-Q
        ("150s", 1002.02 * cos_incl, 1002.02 * sin_incl, 75.), # desligamento e separação do primeiro estágio
        ("200s", 1266.84 * cos_incl, 1266.84 * sin_incl, 100.),
        # ("200s", 1466.84 * cos_incl, 1466.84 * sin_incl, 100.),
        # ("200s", 1666.84 * cos_incl, 1666.84 * sin_incl, 100.),
        # ("200s", 1866.84 * cos_incl, 1866.84 * sin_incl, 100.),
        # ("200s", 2066.84 * cos_incl, 2066.84 * sin_incl, 100.),
        # ("200s", 2266.84 * cos_incl, 2266.84 * sin_incl, 100.),
        # ("200s", 2466.84 * cos_incl, 2466.84 * sin_incl, 100.),
        # ("200s", 2666.84 * cos_incl, 2666.84 * sin_incl, 100.),
        # ("200s", 2866.84 * cos_incl, 2866.84 * sin_incl, 100.),
        # ("200s", 3066.84 * cos_incl, 3066.84 * sin_incl, 100.),
    ]
    #pprint(rocket_times_positions)

    # Momento da observação:
    obstime = Time("2025-12-23T01:02:00", scale="utc")

    # Base de Alcântara:
    if launchsite_gmaps:
        launch_location = get_earth_location_from_gmaps_gps(launchsite_gmaps)
    else:
        launch_location = EarthLocation(
            lat=-2.3825 * u.deg,
            lon=-44.3831 * u.deg,
            height=1. * u.m,
        )
    # Posição Alt-Az no plano local à base de lançamento
    launch_altaz = AltAz(
        location=launch_location,
        obstime=obstime,
    )

    # Posição do observador (Praia de Iracema, Fortaleza, Ceará):
    observer_location = EarthLocation(
        lat=-3.7229 * u.deg,
        lon=-38.5159 * u.deg,
        height=1. * u.m,
    )
    observer_altaz = AltAz(
        location=observer_location,
        obstime=obstime,
    )

    # Poder de resolução de um binóculo, em radianos, para o comprimento de onda em laranja:
    binoc_aperture = 70 * u.mm
    lambda_orange = (605 * u.nm).to(u.mm)
    binoc_theta = 1.22 * lambda_orange / binoc_aperture

    # Poder de resolução do olho humano, considerando abertura média de 4mm
    eye_aperture = 4 * u.mm
    eye_theta = 1.22 * lambda_orange / eye_aperture


    # Diâmetro do foguete (para estimativa grosseira do comprimento angular da "chama")
    rocket_width = 1.4 * u.m

    report_entries = []

    # Para cada posição do foguete, calcular as coordenadas Alt-Az do ponto de vista do
    # observador:
    for rtp in rocket_times_positions:

        # Posição do foguete representada no plano local tangente ("terra plana")
        # pos_enu = CartesianRepresentation(
        #     x=rtp[2] * u.km,
        #     y=rtp[1] * u.km,
        #     z=rtp[3] * u.km,
        # )
        pos_enu = enu_to_altaz_cartesian(east=rtp[1], north=rtp[2], up=rtp[3])

        # Converter posição do foguete no plano local em um frame Alt-Az
        pos_local_altaz = launch_altaz.realize_frame(pos_enu)

        # Converter posição do foguete em coordendas geocêntricas
        pos_local_ecef = pos_local_altaz.transform_to(ITRS(obstime=obstime))

        # debug
        # geo = EarthLocation.from_geocentric(
        #     pos_local_ecef.x,
        #     pos_local_ecef.y,
        #     pos_local_ecef.z,
        # )
        # print(f"{pos_enu=}")
        # print(f"lat={geo.lat}, lon={geo.lon}")

        # Posição em coordenadas Alt-Az do ponto de vista do observador
        target_altaz_from_observer = pos_local_ecef.transform_to(observer_altaz)

        # Comprimento angular da "chama", em radianos
        glare_angular_len = rocket_width.to(u.km) / target_altaz_from_observer.distance

        # A chama seria visível com um binóculo e a olho nu?
        binoc_visible = binoc_theta > glare_angular_len
        naked_eye_visible = eye_theta > glare_angular_len

        report_entries.append(ReportEntry(
            time=rtp[0],
            distance=target_altaz_from_observer.distance,
            az=target_altaz_from_observer.az,
            alt=target_altaz_from_observer.alt,
            binoc_visible=binoc_visible,
            naked_eye_visible=naked_eye_visible,
        ))


        # Imprimir linha do relatório
        #marker = f"{rtp[0]}({target_altaz_from_observer.distance.value:.0f}km)"
        #az = target_altaz_from_observer.az.to(u.deg)
        #alt = target_altaz_from_observer.alt.to(u.deg)
        #print(f"time = {time};\taz = {az:.6f}\talt = {alt:.6f}")
        #print(
        #    f"CustomObjectMgr.addCustomObjectAltAzi("
        #    f"\"{marker}\","
        #    f"\"{to_dms_str(alt)}\" \\* alt = {alt:.2f} *\\,"
        #    f"\"{to_dms_str(az)}\" \\* az = {az:.2f} *\\,"
        #    f"true) // "
        #    f"Visível com binóculo 70mm: {binoc_visible};"
        #    f"Visível a olho nu (4mm): {eye_visible};"
        #)

    #pprint(report_entries)
    return report_entries

def generate_stellarium_script(entries: [ReportEntry]) -> str:
    return reduce(
        lambda cmd, e:
            f"{cmd}CustomObjectMgr.addCustomObjectAltAzi("
            f"\"{e.time}({e.distance.value:.0f}km)\","
            f"\"{to_dms_str(e.alt)}\","
            f"\"{to_dms_str(e.az)}\","
            f"true"
            ");\n"
        ,
        entries,
        "CustomObjectMgr.removeCustomObjects();\n"
    )

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--launchsite-gmaps', type=str, required=True, help='GPS location for Alcantara launch site')
    parser.add_argument('--output-type', type=str, choices=['json', 'stellarium'], default='json', help='Output format: "json" (default) or "stellarium"')
    args = parser.parse_args()
    if not re.match(r"^\s*-?\d+(\.\d+)?\s*,\s*-?\d+(\.\d+)?\s*$", args.launchsite_gmaps):
        parser.error("The --launchsite-gmaps parameter must consist of two decimal numbers separated by a comma (spaces allowed)")
    launch_location = get_earth_location_from_gmaps_gps(args.launchsite_gmaps)
    computation = compute(launch_location=launch_location)
    if args.output_type == "json":
        print(json.dumps([
            {
                "time": e.time,
                "distance_km": float(e.distance.to(u.km).value),
                "az_deg": float(e.az.to(u.deg).value),
                "alt_deg": float(e.alt.to(u.deg).value),
                "binoc_visible": bool(e.binoc_visible),
                "naked_eye_visible": bool(e.naked_eye_visible),
            }
            for e in computation
        ], indent=2))
    elif args.output_type == "stellarium":
        print(generate_stellarium_script(computation))
        #marker = f"{rtp[0]}({target_altaz_from_observer.distance.value:.0f}km)"
        #az = target_altaz_from_observer.az.to(u.deg)
        #alt = target_altaz_from_observer.alt.to(u.deg)
        #print(f"time = {time};\taz = {az:.6f}\talt = {alt:.6f}")
        #print(
        #    f"CustomObjectMgr.addCustomObjectAltAzi("
        #    f"\"{marker}\","
        #    f"\"{to_dms_str(alt)}\" \\* alt = {alt:.2f} *\\,"
        #    f"\"{to_dms_str(az)}\" \\* az = {az:.2f} *\\,"
        #    f"true) // "
        #    f"Visível com binóculo 70mm: {binoc_visible};"
        #    f"Visível a olho nu (4mm): {eye_visible};"

if __name__ == "__main__":
    main()
