# Safety features in the web app (October 2026)

Four additions, all in the existing app (`python app/serve.py --city data/cities/bengaluru.json`).

## From/To limited to the hotspot range

The From/To suggestions now list only places within **800 m of a visible
hotspot** (a camera with risk above 0.25, the same rule the map uses to draw a
hotspot). There are two kinds:

- **Landmarks** inside that range (8 on the Bengaluru bundle, e.g. MG Road
  Metro Station, Cubbon Park, Commercial Street).
- **Approach pairs** such as "North of hotspot near Ulsoor Lake (bcam_0110)" and
  "South of …". A pair is listed only if the safest route between its two ends
  really differs from the shortest. Pick both ends of one pair to see the
  safest route against the fastest.

Typing any other place still works. API: `GET /api/suggestions?near_hotspots=true&range_m=800`.

## SOS to your priority contact

Add contacts under **Emergency contacts**; the starred one gets your SOS.
**Send SOS** reads your location and prepares a WhatsApp or SMS message with a
Google Maps link. **You still tap Send**: the app cannot send messages by
itself, because that needs a paid SMS service and this project avoids API keys.
Contacts are stored only in this browser (localStorage).

## Live tracking

**Live tracking** follows your position on the map and keeps a "Send this
location" link up to date. Each update is sent only when you tap it. For
continuous sharing, WhatsApp's own Live Location is more reliable.

Browsers only share location on `https://`, `http://localhost` or
`http://127.0.0.1`. Opening the app on a LAN address over plain http blocks it.

## Nearby help

**Nearby help** lists the closest hospitals, police stations, fire stations and
mapped fire extinguishers within 3 km, from OpenStreetMap (Overpass API), with
a phone link when OSM has one and a **Safe route here** button. It needs
internet on the first lookup of an area, then uses `data/cache/nearby.json`.
OSM coverage and phone numbers can be incomplete — verify before relying on them.

The helpline chips (112, 100, 101, 108, 1091, 1098) are Indian national numbers,
checked in October 2026; 112 reaches police, fire and ambulance.
