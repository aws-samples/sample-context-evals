# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: MIT-0

"""The rest of the document corpus: ops pages, memos and ticket threads (issue #17).

These grow the corpus to about 40 Markdown documents and 60k tokens, the
volume a real company's policy and ops pages would have, so the documents that
state rules are a small part of what arm C reads and what the knowledge base
retrieves from. None of them states a rule or metric definition (the
knowledge map's exact-sources test checks that); they carry the ordinary
detail around the rules: branch directories, equipment guides, procedures,
routine memos and tickets.

Everything is generated from templates and fixed reference data with a fixed
random seed, so the documents are the same for every dataset seed.
"""

from __future__ import annotations

import random
import re

from context_evals.synthetic.profile import EQUIPMENT_CLASSES, REGIONS, TRAINING_BRANCH, branches

_FIRST = ["Dana", "Luis", "Priya", "Marcus", "Ellen", "Tomas", "Grace", "Andre", "Keiko", "Rafael", "Nora",
          "Owen", "Hannah", "Victor", "Imani", "Pete", "Sofia", "Wes", "Lena", "Caleb", "Marisol", "Jonah",
          "Aisha", "Grant", "Ruth", "Dmitri", "Tessa", "Kofi", "Brooke", "Ivan"]
_LAST = ["Halvorsen", "Ortega", "Raman", "Whitfield", "Nakamura", "Brandt", "Okafor", "Lindqvist", "Moreau",
         "Castillo", "Pruitt", "Delgado", "Sorensen", "Ferreira", "Gallagher", "Iqbal", "Novak", "Beaulieu",
         "Kowalski", "Tran", "McAllister", "Haddad", "Ruiz", "Engstrom", "Abernathy", "Volkov", "Pham", "Ochoa"]


def _name(r: random.Random) -> str:
    return f"{r.choice(_FIRST)} {r.choice(_LAST)}"


def _phone(region_id: int, i: int) -> str:
    # 555 numbers, built so no part of one reads as a branch number.
    return f"555-{110 + region_id * 10 + i:03d}-{2000 + region_id * 371 + i * 53:04d}"


# ---- Branch directories, one page per region.

_SPECIALTIES = {
    1: ["agricultural construction", "wind farm maintenance", "grain elevator work", "pipeline right-of-way"],
    2: ["cold-weather jobs", "hospital and campus construction", "food processing plants", "road work"],
    3: ["petrochemical turnarounds", "refinery maintenance", "storm response", "port and marine work"],
    4: ["mining support", "ski resort construction", "oil and gas field work", "high-altitude jobs"],
    5: ["oil sands support", "agricultural construction", "winter heat and power", "municipal road work"],
    6: ["commercial high-rise", "transit construction", "mining support", "industrial maintenance"],
}

_YARD_NOTES = [
    "The yard gate code changes on the first Monday of each fiscal period; drivers get it from dispatch.",
    "Wash bay is shared with the shop. Book it on the board by the counter before 10:00.",
    "Overflow parking for returns is on the east lot. Do not block the fuel island.",
    "The yard floods in heavy rain; stage aerial units on the gravel pad, not the low lot.",
    "Night drop is available for small tools. Keys go in the lock box at the counter door.",
    "Customer pickups use the north gate; deliveries and returns use the south gate.",
    "Shop has two service bays and one paint booth. Booth time is booked through the regional shop lead.",
    "The branch shares a fuel contract with the regional office. Fuel cards are kept in the dispatch safe.",
]


_LAYOUT = [
    "Ready line along the north fence, sorted by category, aerial units nearest the gate.",
    "Shop line beside the service bays; tag every unit with its work order number.",
    "Returns staged by the wash bay until the return inspection is done.",
    "Small tools in the caged area behind the counter, signed out on the contract.",
    "Trailers parked nose-out along the south fence, chains and binders in the gang box.",
    "Fuel island at the east gate; the spill kit is in the yellow cabinet beside it.",
    "Disposal units fenced off at the back of the yard, tagged for the auction company.",
    "Heaters and ducting stored in the covered bay from April to September.",
]
_WORK = {
    1: ["feedlot and grain storage expansions", "wind farm maintenance contracts", "pipeline maintenance"],
    2: ["hospital and university construction", "food plant shutdowns", "county road programs"],
    3: ["refinery turnarounds in spring and fall", "storm clean-up after hurricanes", "port terminal work"],
    4: ["mine maintenance", "resort construction in summer", "oil and gas pad construction"],
    5: ["oil sands maintenance", "grain terminal construction", "municipal water projects"],
    6: ["condominium towers", "transit line construction", "mine and smelter maintenance"],
}
_WORK_NOTE = [
    "Demand peaks in spring; plan PM for the winter months.",
    "Large plant customers book months ahead; check reservations before promising units.",
    "Weather drives demand here; watch the forecast for storm response.",
    "Expect heavy heater demand from November to March.",
    "Many customers are repeat contractors who know the fleet well.",
]
_NOTE_DATES = ["2024-02-12", "2024-05-06", "2024-08-19", "2024-10-28", "2025-01-20", "2025-04-14",
               "2025-07-07", "2025-09-29", "2026-01-12", "2026-03-23", "2026-06-15", "2026-09-08"]
_NOTES = [
    "New wash-bay separator installed; the old one is out of service.",
    "Second service bay reopened after the roof repair.",
    "Gate camera replaced; footage is kept for 30 days.",
    "Counter moved to the new building at the front of the yard.",
    "Driver vacancy filled; deliveries back to two trucks.",
    "Yard resurfaced; aerial units can use the full ready line again.",
    "Fuel island card reader replaced.",
    "Heater storage bay rebuilt with new racking.",
    "New branch manager started; introduce yourself on the regional call.",
    "Shop technician completed aerial annual-inspection certification.",
    "Customer parking expanded onto the east lot.",
    "Night drop box moved next to the counter door.",
]
_MAKES = ["Prairieline", "Ironbluff", "Northgate", "Redfield", "Summit Works", "Calder", "Brakeman", "Ostrava"]

_LOCAL_DEFAULT = ("Local requirements: oversize loads need a state permit; dispatch arranges it. Noise limits apply "
                  "to night work in town limits, so confirm the hours with the customer before sending a generator "
                  "or compressor for overnight use.")
_LOCAL = {
    "TX": "Local requirements: Texas oversize permits are issued online and usually take one business day. Many "
          "plant sites need a site-specific safety orientation for drivers; dispatch keeps the list of plants and "
          "the drivers who hold each orientation.",
    "LA": "Local requirements: parish road restrictions apply in spring. Plant sites on the river corridor need a "
          "TWIC card for drivers; only drivers who hold one can be dispatched there.",
    "MN": "Local requirements: spring load restrictions limit axle weights on many county roads from March to May. "
          "Check the restriction map before dispatching heavy units.",
    "ND": "Local requirements: spring load restrictions apply on township roads. Winter deliveries carry chains, "
          "a shovel and a survival kit.",
    "AB": "Local requirements: provincial oversize permits are needed for the 20 t excavator. Winter deliveries carry "
          "block heaters and extension cords for overnight parking at the site.",
    "SK": "Local requirements: road bans apply in spring thaw. Confirm the route with dispatch before sending heavy "
          "units to rural sites.",
    "MB": "Local requirements: road bans apply in spring thaw. Winter deliveries carry block heaters.",
    "ON": "Local requirements: municipal noise by-laws limit night work. Half-load season applies to many roads "
          "from March to May; check the route before dispatching heavy units.",
    "CO": "Local requirements: mountain passes may need chains from October to May. Altitude reduces engine power "
          "on some units; the equipment guides note which classes are affected.",
    "UT": "Local requirements: canyon roads may need chains in winter. Oversize permits are issued online.",
    "WY": "Local requirements: high-wind closures are common on the interstate in winter. Check the road report "
          "before sending aerial units.",
    "MT": "Local requirements: high-wind closures and chain requirements are common in winter. Allow extra time for "
          "rural deliveries.",
}


def _branch_directory(region: tuple, rows: list[tuple], r: random.Random) -> str:
    region_id, region_name, country = region
    rvp = _name(r)
    lines = [f"# Branch directory: {region_name}", "",
             f"Owner: {region_name} regional office. Regional VP: {rvp}.", "",
             f"This page lists every customer-facing branch in the {region_name} region, with hours, contacts and "
             "yard notes. Branch managers keep their own entry current; send corrections to the regional office.",
             ""]
    for i, b in enumerate(rows, start=1):
        bid, name, _, city, st, _, currency, opened = b
        mgr, svc, disp = _name(r), _name(r), _name(r)
        spec = r.sample(_SPECIALTIES[region_id], 2)
        notes = r.sample(_YARD_NOTES, 2)
        sat_close = r.choice(["12:00", "13:00", "14:00"])
        lines += [
            f"## Branch {bid}: {name}", "",
            f"- Address: {100 + (bid * 37) % 8000} Industrial Way, {city}, {st}",
            f"- Phone: {_phone(region_id, i)}",
            f"- Opened: {opened:%B %Y}",
            f"- Branch manager: {mgr}",
            f"- Service manager: {svc}",
            f"- Dispatch lead: {disp}",
            f"- Billing currency: {currency}",
            f"- Counter hours: Monday to Friday 6:00 to 17:00; Saturday 7:00 to {sat_close}; closed Sunday",
            f"- Known for: {spec[0]} and {spec[1]}",
            "",
            f"{name} serves customers within about {40 + (bid * 7) % 60} miles of the yard. "
            f"{notes[0]} {notes[1]}",
            "",
            "| Delivery zone | Distance from the yard | Typical trip time | Trip charge |",
            "|---|---|---|---|",
            f"| A | up to {12 + bid % 9} miles | {25 + bid % 20} minutes | standard |",
            f"| B | {12 + bid % 9} to {30 + bid % 15} miles | {45 + bid % 25} minutes | standard |",
            f"| C | beyond {30 + bid % 15} miles | {75 + bid % 40} minutes | quoted by dispatch |",
            "",
            _LOCAL[st] if st in _LOCAL else _LOCAL_DEFAULT,
            "",
            "Staff:",
            "",
            f"- Counter: {', '.join(_name(r) for _ in range(2 + bid % 3))}",
            f"- Drivers: {', '.join(_name(r) for _ in range(2 + bid % 4))}",
            f"- Technicians: {', '.join(_name(r) for _ in range(1 + bid % 3))}",
            f"- Yard: {', '.join(_name(r) for _ in range(1 + bid % 2))}",
            "",
            "Yard layout:",
            "",
            *[f"- {x}" for x in r.sample(_LAYOUT, 3)],
            "",
            f"Regular work in the area: {r.choice(_WORK[region_id])}. {r.choice(_WORK_NOTE)}",
            "",
            "Recent notes:",
            "",
            *[f"- {_NOTE_DATES[(bid + k * 5) % len(_NOTE_DATES)]}: {n}" for k, n in enumerate(r.sample(_NOTES, 3))],
            "",
        ]
    lines += ["## Regional contacts", "",
              f"- Regional VP: {rvp}",
              f"- Regional fleet planner: {_name(r)}",
              f"- Regional shop lead: {_name(r)}",
              f"- Regional safety coordinator: {_name(r)}",
              f"- Regional credit analyst: {_name(r)}", ""]
    return "\n".join(lines)


# ---- Equipment guides, one page per category group.

_GROUPS = {
    "aerial": ("Aerial work platforms", {"Aerial"}),
    "earthmoving": ("Earthmoving", {"Earthmoving"}),
    "material-handling-and-power": ("Material handling and power", {"Material handling", "Power"}),
    "general-equipment": ("General equipment", {"Air", "Climate", "Trench safety", "Compaction", "Trucks",
                                                  "Concrete", "General"}),
}

_CATEGORY_TEXT = {
    "Aerial": dict(
        use="lifting workers and tools to height for installation, maintenance and inspection work",
        jobs=["ceiling and lighting installation", "steel erection", "facade and glazing work",
              "sign installation", "warehouse racking", "tree trimming near structures"],
        checks=["platform gate latches and closes on its own", "emergency lowering works from the ground station",
                "tilt alarm sounds on a test slope", "no hydraulic weeps at the cylinders or hoses",
                "tyres or tracks free of cuts and embedded debris", "decals, load chart and manual are present"],
        safety="Operators must hold a current platform operator card and wear a harness with a short lanyard "
               "on boom lifts. Never use a platform as a crane, and never climb the guardrails.",
        delivery="Aerial units travel on a beavertail or a lowboy depending on stowed height. Check the stowed "
                 "height against the trailer before loading, and chain at the points marked on the chassis."),
    "Earthmoving": dict(
        use="digging, grading, loading and moving soil, rock and debris",
        jobs=["foundation excavation", "utility trenching", "site grading", "demolition clean-up",
              "landscaping", "snow clearing"],
        checks=["bucket teeth and cutting edge within wear limits", "no cracked welds on the boom or loader arms",
                "track tension within the marked range", "quick coupler locks and the indicator shows locked",
                "seat belt and operator presence system work", "hour meter reading recorded on the ticket"],
        safety="Call before you dig: the customer is responsible for utility locates, but counter staff should "
               "ask whether locates are done. Keep the swing radius clear and never lift over people.",
        delivery="Most earthmoving units move on a tag trailer; the 20 t excavator needs a lowboy and, in some "
                 "states, an oversize permit. Dispatch arranges permits; allow two business days."),
    "Material handling": dict(
        use="lifting and placing loads on pallets, forks and attachments",
        jobs=["unloading deliveries", "placing materials on upper floors", "warehouse moves", "framing packages",
              "roofing material placement"],
        checks=["forks free of cracks and bent tips", "chains and mast free of excess play",
                "load chart matches the fitted attachment", "outriggers deploy and retract fully",
                "horn, lights and backup alarm work", "no fuel or hydraulic leaks under the unit"],
        safety="Telehandler operators need specific training on the load chart; a telehandler is not a "
               "forklift. Warehouse forklifts are for flat, hard floors only.",
        delivery="Telehandlers ship on a tag trailer with forks lowered and chained. Warehouse forklifts ship on "
                 "a liftgate truck and must not be driven on gravel."),
    "Power": dict(
        use="temporary power and light for job sites, events and outages",
        jobs=["job site power", "night work lighting", "event power", "standby power during outages",
              "dewatering pump power"],
        checks=["fuel tank cap and seal intact", "coolant and oil at the marks", "breakers reset and labelled",
                "ground rod and cable supplied", "tow hitch, safety chains and lights work",
                "hour meter reading recorded on the ticket"],
        safety="Only a qualified electrician may connect a generator to a building's wiring, and only through a "
               "transfer switch. Light towers must be lowered before towing.",
        delivery="Towable generators and light towers go out behind a pickup. Larger generators need a flatbed. "
                 "Confirm the customer's hitch size when the unit is towed by the customer."),
    "Air": dict(
        use="compressed air for pneumatic tools, sandblasting and cleaning",
        jobs=["jackhammer work", "sandblasting", "pipe testing", "pneumatic nailing on framing jobs"],
        checks=["safety valve tested", "hoses and whip checks present", "air filter clean", "no oil in the discharge"],
        safety="Whip checks are required on every hose connection. Never point an air line at a person.",
        delivery="Compressors tow behind a pickup. Hoses and tools go in the bed, never on the compressor frame."),
    "Climate": dict(
        use="heating enclosed work areas so that concrete, paint and drywall can cure in cold weather",
        jobs=["concrete curing", "winter framing", "drywall and paint", "tent heating"],
        checks=["flame sensor and thermostat work", "ducting free of tears", "fuel lines and fittings tight",
                "carbon monoxide warning decal present"],
        safety="Indirect-fired heaters vent exhaust outside the space, but the burner itself must sit outside "
               "the enclosure. Supply a CO monitor with every unit.",
        delivery="Heaters ship on a flatbed with ducting coiled on top. Fuel is the customer's responsibility "
                 "unless a fuel service contract is on the order."),
    "Trench safety": dict(
        use="protecting workers in trenches from cave-ins",
        jobs=["utility trenching", "sewer and water line installation", "manhole work"],
        checks=["panels free of bends and cracked welds", "spreaders and pins all present",
                "tabulated data sheet supplied", "lifting points inspected"],
        safety="A competent person must inspect the trench every day. Shoring is installed and removed from "
               "outside the trench.",
        delivery="Shoring boxes travel on a flatbed and are unloaded with the customer's excavator or a "
                 "truck-mounted crane."),
    "Compaction": dict(
        use="compacting soil, gravel and asphalt",
        jobs=["paver and slab base preparation", "trench backfill", "parking lot patching", "road shoulders"],
        checks=["drum or plate free of cracks", "vibration on and off works", "water spray system works on rollers",
                "throttle and dead-man control work"],
        safety="Wear hearing protection and steel-toed boots. Rollers must never be used across slopes.",
        delivery="Plate compactors go in a pickup bed with a ramp. Ride-on rollers need a tag trailer."),
    "Trucks": dict(
        use="hauling water and material on and off site",
        jobs=["dust control", "hauling fill", "site clean-up", "compaction water"],
        checks=["DOT inspection sticker current", "lights, brakes and horn work", "water pump and spray bar work",
                "tailgate latches"],
        safety="Drivers need the licence class the truck requires. The customer supplies the driver unless an "
               "operated rental is on the order.",
        delivery="Trucks are driven to the site by Tallgrass drivers and dropped with a full tank."),
    "Concrete": dict(
        use="cutting and finishing concrete and masonry",
        jobs=["slab cutting", "expansion joints", "utility cuts", "demolition"],
        checks=["blade guard secure", "water feed works", "belt tension correct", "blade not supplied unless ordered"],
        safety="Use water feed for every cut to control silica dust. Blades are sold, not rented.",
        delivery="Walk-behind saws go in a pickup bed with a ramp and are strapped upright."),
    "General": dict(
        use="cleaning equipment and surfaces on job sites",
        jobs=["equipment cleaning", "graffiti removal", "surface preparation", "plant wash-downs"],
        checks=["burner fires and shuts off", "wand and hose free of leaks", "unloader valve works",
                "fuel and water filters clean"],
        safety="Hot-water washers reach scalding temperatures; never use one on people or animals.",
        delivery="Washers go on a utility trailer or in a pickup bed with the hose reel strapped down."),
}

_SPEC_ROWS = {
    "Aerial": ["Working height", "Platform capacity", "Machine weight", "Stowed height", "Drive"],
    "Earthmoving": ["Operating weight", "Dig depth", "Bucket width", "Engine power", "Transport width"],
    "Material handling": ["Lift capacity", "Lift height", "Machine weight", "Fork length", "Drive"],
    "Power": ["Output", "Fuel tank", "Run time at half load", "Weight", "Outlets"],
    "Air": ["Air delivery", "Pressure", "Fuel tank", "Weight"],
    "Climate": ["Heat output", "Fuel use", "Duct outlets", "Weight"],
    "Trench safety": ["Panel size", "Maximum depth", "Weight", "Spreaders"],
    "Compaction": ["Plate or drum width", "Centrifugal force", "Weight", "Travel speed"],
    "Trucks": ["Tank or box capacity", "GVWR", "Licence class", "Pump"],
    "Concrete": ["Blade size", "Cut depth", "Engine power", "Weight"],
    "General": ["Pressure", "Flow", "Burner", "Weight"],
}


_OPERATING = {
    "Aerial": [
        "Set up on firm, level ground and check overhead for power lines before raising the platform. Keep "
        "the {name} at least 10 feet from energized lines, more for higher voltages.",
        "", "Wind limits are on the decal. Electric slab models are rated for indoor use only on many makes. "
        "Rough-terrain models can be used outdoors within the rated wind speed.",
        "", "Charge electric units overnight and at breaks; a flat battery mid-job is the most common call we "
        "get. Engine-powered units are refuelled with the platform lowered."],
    "Earthmoving": [
        "Walk the site with the customer's operator before work starts if they're new to the {name}. Note "
        "soft ground, slopes, overhead lines and buried services that have been located.",
        "", "Grease the pins daily; the customer is responsible for daily greasing on long rentals, and the "
        "grease gun goes out with the unit.",
        "", "Long rentals get a service visit every 250 engine hours. Dispatch schedules it from the telematics "
        "hours."],
    "Material handling": [
        "Read the load chart for the fitted attachment before every lift. The {name}'s capacity drops "
        "quickly as the boom extends.",
        "", "Use the outriggers on soft ground when the unit has them. Never travel with a raised load.",
        "", "Forks and attachments are inspected on every return; bent forks are replaced, not straightened."],
    "Power": [
        "Place the {name} on level ground, away from doors, windows and air intakes, and ground it as the "
        "manual describes.",
        "", "Size the load before delivery: motors draw several times their running current at start-up. The "
        "counter can help estimate the load from the customer's list of equipment.",
        "", "Long rentals get a service visit every 250 engine hours, scheduled by dispatch."],
    "Air": [
        "Keep the {name} level and upwind of the work, and drain the water separator daily.",
        "", "Match hose size to the tool; long runs of small hose starve the tool of air."],
    "Climate": [
        "Set the {name} outside the enclosure and run the ducting in. Keep the fuel tank and the burner away "
        "from combustible materials.",
        "", "Check the CO monitor every shift. If it alarms, shut down and ventilate before re-entering."],
    "Trench safety": [
        "Install the {name} before workers enter the trench, and remove it only after they're out.",
        "", "The tabulated data sheet gives the maximum depth for each soil type; the customer's competent "
        "person decides which applies."],
    "Compaction": [
        "Compact in lifts no thicker than the manual allows. Water granular material lightly for best "
        "results with the {name}.",
        "", "Never leave a running unit unattended on a slope."],
    "Trucks": [
        "The {name} goes out with a pre-trip inspection sheet; the driver completes it every day.",
        "", "Water trucks are filled only from approved hydrants or the yard fill point."],
    "Concrete": [
        "Mark the cut line and check for embedded services before cutting with the {name}.",
        "", "Cut wet to control dust and cool the blade; never cut dry with a wet blade."],
    "General": [
        "Run the {name} on level ground with a clear drain path for wash water. Wash water from engines and "
        "equipment must be contained where local rules require.",
        "", "Flush the coil with clean water before storage in freezing weather."],
}

_REGION_NOTE = [
    "demand for the {name} peaks from April to October; book ahead for large jobs.",
    "steady demand all year from plant maintenance customers.",
    "most rentals of the {name} are long jobs of a month or more on construction sites.",
    "short rentals dominate; expect units back within the week.",
    "storm response can empty the ready line in a day; the regional planner holds a reserve.",
    "cold-weather starting kits go out with every unit from November to March.",
    "many rentals are for government and utility customers, who usually supply a purchase order.",
    "homeowner demand is high on weekends in summer for the smaller units.",
]

_MAKE_NOTE = [
    "the most common make in the class. Parts are stocked at every regional shop.",
    "older units, being replaced as they reach disposal age. Controls differ from the newer makes; give "
    "customers a familiarization.",
    "newer units with telematics fitted at the factory. The fault codes show in the fleet system.",
    "a small number of units, mostly in the Canadian regions. Parts come from the dealer in two to three days.",
    "bought used in 2023. Check the service history before renting for long jobs.",
    "the preferred make for new purchases. Dealer support is good in every region.",
]
_PRE_DELIVERY = [
    "Ready-line tag shows a completed return inspection and no open work order.",
    "Fuel or charge full; fluids at the marks.",
    "Operator's manual, load chart and safety decals present and readable.",
    "Attachments on the contract are loaded and chained separately.",
    "Hour meter reading recorded on the delivery ticket.",
]

_ATTACH = {
    "Aerial": ["Pipe and panel cradles for glazing and duct work", "Platform work lights",
               "Non-marking tyres for finished floors", "Material trays for tools and fasteners"],
    "Earthmoving": ["Buckets in several widths, including a grading bucket", "Hydraulic breaker",
                    "Auger with 9, 12 and 18 inch bits", "Pallet forks", "Thumb for grabbing debris"],
    "Material handling": ["Carriage-mounted jib", "Truss boom", "Bucket for loose material", "Fork extensions"],
    "Power": ["Distribution box with GFCI outlets", "Cable ramps", "Fuel cell for extended run time"],
    "Air": ["50 ft hoses with whip checks", "Jackhammer and clay spade", "In-line oiler"],
    "Climate": ["Additional ducting runs", "Thermostat kit", "Fuel cell for extended run time"],
    "Trench safety": ["Spreader extensions", "Ladders sized for the trench depth", "Lifting chains"],
    "Compaction": ["Urethane pad for pavers", "Water tank kit"],
    "Trucks": ["Spray bar and side sprays", "Hose reel with nozzle"],
    "Concrete": ["Diamond blades in several sizes (sold)", "Water tank kit", "Dust shroud"],
    "General": ["Surface cleaner", "Extension wands", "Detergent injector"],
}

_FAQ = {
    "Aerial": [("Can it be used outdoors?", "Rough-terrain models can; electric slab models are for flat, hard "
                "surfaces and calm conditions only. Check the wind rating on the {name}'s decal."),
               ("Do I need a licence?", "Operators need platform training; we can refer you to a course."),
               ("Will it fit through a standard door?", "Check the stowed width on the specification table.")],
    "Earthmoving": [("Can I get it with an operator?", "Operated rentals are quoted by the branch manager."),
                    ("Do you supply the locates?", "No. The customer arranges utility locates before digging."),
                    ("What fuel does it take?", "Diesel. The {name} goes out full and is checked on return.")],
    "Material handling": [("Can it lift people?", "Only with an approved work platform attachment and the "
                           "manufacturer's procedure; ask the branch manager first."),
                          ("Can I use it on a slope?", "Only within the slope limits on the {name}'s load chart.")],
    "Power": [("Can I plug it into my building?", "Only through a transfer switch installed by an electrician."),
              ("How long will it run?", "The specification table gives typical run time; heavy loads shorten it.")],
    "Air": [("What tools will it run?", "Most hand-held pneumatic tools; check the tool's air demand.")],
    "Climate": [("Can I use it inside a closed building?", "The burner must sit outside the enclosure; only the "
                 "ducting goes in. A CO monitor goes out with every {name}.")],
    "Trench safety": [("Who installs it?", "The customer's competent person; we deliver and pick up.")],
    "Compaction": [("Can it compact clay?", "Plate compactors work best on granular material; ask about a "
                    "rammer for clay.")],
    "Trucks": [("Do I need a CDL?", "The licence class is on the specification table.")],
    "Concrete": [("Are blades included?", "No. Blades are sold, sized to the saw and the material.")],
    "General": [("Can I use it indoors?", "Only with ventilation; the burner exhaust must be vented outside.")],
}

_TROUBLE = {
    "Aerial": [("Platform won't lift", "Check that the unit is on level ground and the tilt alarm isn't sounding."),
               ("Drive is slow", "Platform raised units drive at creep speed; lower fully for normal speed."),
               ("Battery flat", "Charge overnight from a 120 V outlet; call dispatch if it won't hold charge.")],
    "Earthmoving": [("Engine won't start", "Check the battery disconnect and the operator presence lever."),
                    ("Hydraulics slow when cold", "Run the engine for ten minutes before working the hydraulics."),
                    ("Track came off", "Stop work and call the branch; do not try to refit it.")],
    "Material handling": [("Boom won't extend", "Check the load chart; the unit locks out over-capacity lifts."),
                          ("Outriggers won't retract", "Raise the boom slightly to unload them, then retract.")],
    "Power": [("No output", "Check the main breaker and the GFCI outlets; reset once only."),
              ("Shuts down under load", "Reduce the load; the unit protects itself from overload.")],
    "Air": [("Low pressure", "Check for open fittings and hose leaks; whip checks must stay fitted.")],
    "Climate": [("No flame", "Check fuel; the flame sensor locks out after three failed starts."),
                ("Cycling on and off", "Move the thermostat sensor away from the duct outlet.")],
    "Trench safety": [("Panel bent", "Stop using the box and call the branch for a replacement.")],
    "Compaction": [("No vibration", "Check the throttle is fully open; vibration needs full speed.")],
    "Trucks": [("Pump won't engage", "Engage the PTO with the truck stopped and in neutral.")],
    "Concrete": [("Blade glazing", "Dress the blade on an abrasive block or use a softer-bond blade.")],
    "General": [("No hot water", "Check burner fuel and that the burner switch is on.")],
}


def _spec_value(row: str, cls: tuple, k: int) -> str:
    cid, name, cat, cost, rate, _ = cls
    base = cid * 7 + k * 3
    if "weight" in row.lower() or row == "GVWR":
        # Steps of 250 lb, so no weight reads as a branch number.
        return f"{(cost // 8 + base * 11) // 250 * 250:,} lb"
    rated = re.search(r"(\d+) ft", name)
    if row == "Working height" and rated:
        return f"{int(rated.group(1)) + 6} ft"
    if row == "Stowed height":
        return f"{6 + base % 4} ft {base % 12} in"
    if "height" in row.lower() or "depth" in row.lower():
        return f"{8 + base % 30} ft"
    if "capacity" in row.lower():
        return f"{(base * 37) % 9000 + 500:,} lb" if cat != "Trucks" else f"{2 + base % 10} yd or 2,000 gal"
    if "power" in row.lower() or row == "Output":
        return f"{20 + (base * 13) % 300} hp" if row != "Output" else f"{40 + base % 160} kW"
    if row in ("Drive", "Licence class", "Pump", "Burner", "Outlets", "Spreaders"):
        return {"Drive": "2WD or 4WD by unit", "Licence class": "Class B", "Pump": "PTO-driven",
                "Burner": "Diesel", "Outlets": "120 V and 240 V", "Spreaders": "Adjustable"}[row]
    if "width" in row.lower() or "size" in row.lower():
        return f"{24 + base % 72} in"
    return "see the unit's data plate"


def _equipment_guide(title: str, cats: set[str]) -> str:
    classes = [c for c in EQUIPMENT_CLASSES if c[2] in cats]
    lines = [f"# Equipment guide: {title}", "",
             "Owner: Fleet Management. For counter staff, drivers and yard staff.", "",
             "This guide describes each equipment class in the group: what it's for, the jobs customers usually "
             "rent it for, its typical specifications, the return inspection and the delivery notes. "
             "Specifications vary by make and model; the unit's data plate is the authority.", ""]
    for cls in classes:
        cid, name, cat, cost, rate, _ = cls
        t = _CATEGORY_TEXT[cat]
        lines += [f"## Class {cid}: {name}", "",
                  f"Category: {cat}. The {name.lower()} is used for {t['use']}. Customers most often rent it for "
                  f"{', '.join(t['jobs'][:-1])} and {t['jobs'][-1]}.", "",
                  "### Typical specifications", "", "| Specification | Typical value |", "|---|---|"]
        lines += [f"| {row} | {_spec_value(row, cls, k)} |" for k, row in enumerate(_SPEC_ROWS[cat])]
        lines += ["", "### Return inspection", "",
                  "Yard staff complete the return inspection before the unit goes back in the ready line:", ""]
        lines += [f"- {c[0].upper()}{c[1:]}." for c in t["checks"]]
        lines += ["", "### Operating notes", ""]
        lines += [x.format(name=name.lower()) for x in _OPERATING[cat]]
        lines += ["", "### Regional notes", ""]
        for k, (_, region_name, _) in enumerate(REGIONS):
            lines += [f"- **{region_name}**: {_REGION_NOTE[(cid + k) % len(_REGION_NOTE)].format(name=name.lower())}"]
        lines += ["", "### Makes in the fleet", ""]
        for k, make in enumerate(_MAKES[cid % 5: cid % 5 + 3]):
            lines += [f"- **{make}**: {_MAKE_NOTE[(cid + k) % len(_MAKE_NOTE)]}"]
        lines += ["", "### Before it leaves the yard", ""]
        lines += [f"- {x}" for x in _PRE_DELIVERY]
        lines += ["", "### Common attachments and accessories", ""]
        lines += [f"- {a}" for a in _ATTACH[cat]]
        lines += ["", "### Questions customers ask at the counter", ""]
        for q, a in _FAQ[cat]:
            lines += [f"**{q}** {a.format(name=name.lower())}", ""]
        lines += ["### On-site troubleshooting", "", "| Symptom | What to tell the customer |", "|---|---|"]
        lines += [f"| {sym} | {act} |" for sym, act in _TROUBLE[cat]]
        subs = [c[1] for c in EQUIPMENT_CLASSES if c[2] == cat and c[0] != cid]
        lines += ["", "### Substitutes", "",
                  (f"When no {name.lower()} is free, the counter may offer: {', '.join(subs)}. Check that the "
                   "substitute suits the job before offering it." if subs else
                   f"There is no direct substitute for the {name.lower()} in the fleet. Ask the regional fleet "
                   "planner whether another branch has one free.")]
        lines += ["", "### Safety", "", t["safety"], "", "### Delivery", "", t["delivery"], "",
                  f"Replacement cost for the class is reviewed every year by Fleet Management. Ask the regional "
                  f"fleet planner before substituting another class for a {name.lower()}.", ""]
    return "\n".join(lines)


# ---- Procedure pages: hand-written, longer prose.

DISPATCH = """\
# Dispatch and delivery procedures

Owner: Rental Operations. Applies to every branch with a delivery truck.

## 1. The dispatch board

Every branch keeps a dispatch board for the next three business days. Each delivery, pickup and
transfer is a ticket on the board with the contract or transfer number, the unit, the address, the
time window and the driver. The dispatch lead builds the board each afternoon for the next day and
confirms windows with customers by phone or text before 16:00.

## 2. Delivery windows

- Standard windows are 7:00 to 11:00 and 11:00 to 15:00. Customers can ask for a specific time; the
  dispatch lead decides whether the board allows it.
- First-thing deliveries (before 7:00) are offered for heaters, light towers and generators during
  outages and storms. Charge the after-hours trip rate.
- Never promise a delivery window that the board can't support. A late delivery costs more goodwill
  than a later window.

## 3. Loading

- The driver walks around every unit before loading and notes any damage on the delivery ticket with a
  photo. If damage is found, the unit doesn't go out until the yard lead decides.
- Check the stowed height and the trailer deck height against the route's lowest clearance. The
  regional office keeps a list of low bridges on common routes.
- Chain at the points marked on the chassis. Four points minimum; six for units over 20,000 lb.
- Attachments, buckets and forks are chained separately.

## 4. At the site

- The driver confirms the drop location with the customer's site contact. If nobody is on site, the
  driver calls dispatch, and dispatch calls the customer. Don't drop a unit at an unattended site
  without the customer's say-so in writing (a text is enough).
- The driver gives a short familiarization on the controls if the customer asks, and records it on the
  ticket. This is not operator training.
- The customer signs the delivery ticket. Unsigned tickets go to the branch manager the same day.

## 5. Pickups

- When a customer says they are finished with a unit, the counter enters it in the rental system at the
  time of the call, and dispatch schedules a pickup.
- Pickups are scheduled in the order the calls came in, except that units needed for another
  customer's reservation are picked up first.
- If the unit can't be reached (locked site, blocked access), the driver photographs the obstruction
  and dispatch calls the customer to rebook.
- The driver walks around the unit at pickup and notes any damage on the pickup ticket with photos.

## 6. Transfers between branches

- Transfers are requested by the regional fleet planner, not by branches directly.
- The sending yard prepares the unit (clean, fuelled, inspected) and the receiving yard confirms receipt
  in the rental system the day the unit arrives.
- Units in transit are not available for rental at either branch.

## 7. Fuel and fluids

- Trucks are fuelled at the end of each shift. Fuel cards are signed out and back in at dispatch.
- Diesel exhaust fluid is topped up at every fuelling for trucks that need it.

## 8. Incidents on the road

- Any collision, however small, is reported to the dispatch lead and the regional safety coordinator
  before the driver leaves the scene.
- A load that shifts in transit is re-secured before the truck moves again.
- Drivers do not use phones while driving. Dispatch calls go to voicemail until the driver is parked.

## 9. Records

Delivery and pickup tickets are scanned into the rental system at the end of each day and the paper
copies are kept at the branch for one year.
"""

COUNTER = """\
# Counter procedures

Owner: Rental Operations. For counter staff at every branch.

## 1. Opening the counter

- Log in to the rental system and the card terminal before the doors open.
- Check the reservations for the day and pull the units on the ready line.
- Check the overnight voicemail and the counter inbox for calls and emails from customers who are
  finished with units, and record each one in the rental system with the time of the message.

## 2. Finding the customer

- Search by account number, phone number or company name. If you find two records with the same name,
  use the record that isn't flagged as deleted; if both look live, ask the branch manager.
- New customers are set up in the rental system with a cash account until Credit approves terms.
- Job or site accounts are set up under the customer's main account when the customer asks for
  separate invoices per job.

## 3. Writing a contract

- Pick the units from the ready line. Never write a contract on a unit that is in the shop, in transit
  or reserved for another customer.
- Quote the rate from the current rate card. Discounts need an account manager's approval in the system.
- Offer the damage waiver on every unit and record the customer's choice. Don't describe what the
  waiver covers; refer the customer to the Credit Policy.
- Enter the expected return date the customer gives you.
- Enter the purchase order number if the customer gives one, and the job site for delivered units.
- Print two copies of the contract; the customer signs both and keeps one.

## 4. Walk-in pickups

- Check the customer's licence and the towing vehicle's hitch for towable units.
- Walk around the unit with the customer and note existing damage on the contract.
- Give a short familiarization on the controls. This is not operator training.

## 5. When a customer calls

- When a customer calls or emails to say they are finished with a unit, record it in the rental system at
  the time of the call, with the time of day, and tell dispatch.
- When a customer asks to keep a unit longer, update the expected return date and note who asked.
- When a customer reports a breakdown, open a service request and ask dispatch whether a swap is
  possible the same day.

## 6. Returns at the counter

- Walk-in returns are checked by the yard before the customer leaves. The yard records fuel used,
  damage and the hour meter reading.
- Damage found on return is photographed and passed to the shop for assessment.

## 7. Payments

- Cash accounts pay by card at the counter. Take a card pre-authorization when the contract is written.
- Account customers are invoiced; the counter does not take payments on account balances. Refer those
  calls to Credit.

## 8. End of day

- Reconcile the card terminal against the rental system.
- Check that every unit that left the yard today is on a contract or a transfer.
- Leave a note for the morning shift about anything unresolved.
"""

YARD = """\
# Yard and shop procedures

Owner: Fleet Management. For yard staff, technicians and service managers.

## 1. The ready line

A unit is on the ready line when it is clean, fuelled, inspected and has no open work order. Only units
on the ready line can be rented. The yard lead walks the ready line every morning and moves anything
that isn't ready to the shop line.

## 2. Return inspection

Every returned unit gets a return inspection before it goes back on the ready line. The inspection
follows the checklist for the equipment class in the equipment guides. The yard records fuel used,
the hour meter reading and any damage in the rental system. A unit with damage goes to the shop
line with photos attached.

## 3. Work orders

- Every shop visit is a work order in the rental system, opened when the unit goes into the shop and
  closed when it comes out.
- Work order types are preventive maintenance (PM), repair and damage. Damage work orders are linked to
  the damage claim so the claim amount can be assessed.
- Technicians book labour hours on the work order at the end of each shift.

## 4. Preventive maintenance

- PM intervals are set by the manufacturer's schedule, by hours or by calendar, whichever comes first.
- The rental system flags units that are due. The service manager schedules PM for idle units first.
- Annual inspections for aerial units and cranes are recorded with the inspector's name and certificate
  number.

## 5. Parts

- Parts are ordered through procurement. Urgent parts can be bought locally with the branch card, up to
  the branch limit, with the receipt attached to the work order.
- Parts moved between branches are recorded as parts transfers.

## 6. Damage assessment

- The shop assesses the cost of repairing damage found on return: parts, labour and outside services.
- The assessed amount and photos go to the branch manager, who opens the damage claim.
- Units beyond economic repair are referred to the regional fleet planner for disposal.

## 7. Disposal

- Units are sold at auction or to dealers when the regional fleet planner decides. The unit stays in
  the fleet until the sale closes, and it is taken off the ready line when the disposal is approved.

## 8. Housekeeping

- Keep the wash bay clear. Wash water goes through the separator; never into the storm drain.
- Used oil, filters and batteries go in the marked containers for collection.
- Spills are cleaned up immediately and reported to the regional safety coordinator.
"""

SAFETY = """\
# Safety program

Owner: Environmental, Health and Safety. Applies to all employees and contractors at Tallgrass sites.

## 1. Our commitment

Everyone goes home the way they came to work. Any employee can stop any job they believe is unsafe,
without fear of consequences.

## 2. Personal protective equipment

- Hard hat, safety glasses, high-visibility vest and steel-toed boots in the yard and shop at all times.
- Hearing protection near running engines, compressors and compactors.
- Harness and short lanyard on boom lifts, in the yard and on demonstrations.
- Cut-resistant gloves when handling blades, chains and wire rope.

## 3. Training

- New employees complete the yard safety orientation before working in the yard.
- Forklift and telehandler operators must hold a current operator card for the class they operate.
- Drivers complete the defensive driving course in their first fiscal quarter.
- Technicians complete lockout and tagout training before working on any unit.

## 4. Incidents and near misses

- Report every incident and near miss to your manager and the regional safety coordinator the same day.
- The regional safety coordinator investigates and records the incident in the safety system within two
  business days.
- Lessons learned are shared at the next safety meeting at every branch in the region.

## 5. Safety meetings

- Every branch holds a short safety meeting at the start of each week, and a longer meeting each fiscal
  period with a topic set by the safety team.
- Attendance is recorded in the HR system.

## 6. Customer safety

- Counter staff ask whether the customer's operators are trained for the equipment they are renting.
- Familiarization on the controls is given on request, and recorded on the contract or delivery ticket.
- Manuals and load charts stay with the unit.

## 7. Hazardous materials

- Fuel, oil, coolant and batteries are stored in the marked areas.
- Safety data sheets are kept at the counter and in the shop.

## 8. Audits

The safety team audits each branch once a year. Findings go to the branch manager and the regional VP,
with a date for each corrective action.
"""

WAREHOUSE_GUIDE = """\
# Data warehouse quick reference

Owner: Data team. For analysts who are new to the rental data warehouse.

## Getting access

Request access in the access portal; your manager approves it. Access is read-only. The warehouse
refreshes nightly from the rental system, usually finishing by 06:00 Central.

## Table names

The warehouse keeps the rental system's own table and column names, which are abbreviated. Some
common prefixes:

| Prefix | Means |
|---|---|
| `ord_` | rental contracts ("orders" in the rental system): header, lines, events |
| `inv_` | customer invoices |
| `ar_` | accounts receivable: payments |
| `cust_` | customers and their billing accounts |
| `ast_` | fleet units and transfers |
| `eqp_` | equipment classes |
| `rt_` | rate cards |
| `svc_` | shop work orders |
| `dmg_` | damage claims |
| `brnch`, `rgn` | branches and regions |
| `fsc_` | fiscal calendar |
| `fin_`, `fleet_`, `sls_`, `cust_` | reporting tables built by Finance, Fleet and Sales ops |
| `hr_`, `mkt_`, `prc_`, `it_` | other departments' data; not rental data |

Columns follow the same style: `_id` keys, `_dt` dates, `_ts` timestamps, `_cd` codes, `_amt` amounts,
`_flg` and `_ind` flags, `_nm` names.

## Tables to avoid

- `stg_` tables are the nightly staging load. They hold only the latest load window for large tables,
  and every column is text.
- Tables with `_bkp_` and a date are one-off backups taken before a change. They are not refreshed.
- Tables ending in `_test` are samples used to test reports.
- Versioned tables (`_v1`, `_v2`, `_old`) were built for projects that may have ended. Check with the
  owner before using one.

## Asking for help

Open a ticket in the data team's queue. Include the table names and the query you ran.
"""

MONTH_END = """\
# Month-end close checklist

Owner: Accounting. For branch managers, regional office staff and FP&A.

## Before the last day of the fiscal period

- Branch managers make sure every unit that is off rent is recorded in the rental system, and every open
  contract has a current expected return date.
- Dispatch scans all delivery and pickup tickets.
- The shop closes work orders that are finished, and books labour hours.

## Last day of the period

- Invoices for contracts completed in the period are raised by the rental system overnight.
- Rebills requested during the period must be approved by the branch manager by 15:00 Central.
- The counter reconciles card payments against the rental system.

## First two business days of the next period

- Accounting posts revenue and receivables from the rental system to the general ledger.
- Canadian results are translated to USD as set out on the finance metric definitions page.
- FP&A publishes the flash results to the regional VPs.

## By the fifth business day

- FP&A publishes the period's branch scorecards and the regional revenue reports.
- Credit publishes the receivables aging.
- Fleet Management publishes the fleet report.

## Who to ask

- Accounting: postings, accruals and the general ledger.
- FP&A: metric definitions, scorecards and forecasts.
- Credit: receivables, collections and damage claims.
"""

SALES_COMP = """\
# Sales compensation plan overview, FY2026

Owner: Sales Operations. For sales representatives and their managers.

## Plan components

- **Base salary**, set by role and region.
- **Revenue commission** on rental revenue from the rep's assigned accounts, paid monthly.
- **New account bonus** for each new customer whose first contract is written in the fiscal year and
  who rents again within the same fiscal year.
- **Fleet utilization kicker** for reps at branches that beat their utilization target for the quarter.

## Assigned accounts

Accounts are assigned to a rep in the rental system. Walk-in business and unassigned accounts don't
earn commission. Account transfers between reps take effect at the start of the next fiscal period.

## Measuring performance

- Revenue and customer counts for the plan come from FP&A's certified reporting, using the definitions
  on the finance metric definitions page.
- Sales ops publishes monthly dashboards for reps and managers. Where a dashboard and FP&A's reporting
  differ, FP&A's figures are used for pay.

## Disputes

Raise a dispute with your manager within one fiscal period of the statement. Sales ops reviews
disputes each quarter.

## Plan changes

The plan can change at the start of a fiscal year. Mid-year changes are announced at least one fiscal
period in advance.
"""

RENTAL_SYSTEM_GUIDE = """\
# Rental system user guide

Owner: IT. For counter staff, dispatch, yard staff and branch managers.

## Signing in

Sign in with your network account. Passwords expire every 90 days. If you're locked out, use the
self-service reset page or open an IT ticket.

## Main screens

- **Counter**: write contracts, look up customers and accounts, record customer calls.
- **Dispatch**: the dispatch board, delivery and pickup tickets, transfers.
- **Yard**: return inspections, the ready line, fuel and hour meter readings.
- **Shop**: work orders, parts, labour hours.
- **Billing**: invoices, rebills, credit notes. Only branch managers and billing staff can see it.
- **Reports**: branch reports. The fleet dashboard is linked from here.

## Contracts

- A contract can have several lines, one unit each.
- Each line records events as they happen: on rent, the customer's call when they are finished, the
  return to the yard, and swaps.
- A contract is closed when every unit on it is back in the yard.

## Status codes

Contracts show a status code on the counter screen. The help panel on the counter screen lists the
codes.

## Rebills

If an invoice was wrong, billing staff create a rebill from the Billing screen. The rebill links back
to the invoice it corrects.

## Offline mode

If the network is down, the counter can write paper contracts on the pre-numbered forms in the
counter drawer. Enter them in the rental system as soon as the network is back, using the paper
contract number in the PO field note.

## Getting help

Open an IT ticket from the help menu, or call the IT service desk.
"""


FLEET_PLANNING = """\
# Fleet planning guide

Owner: Fleet Management. For regional fleet planners and branch managers.

## 1. What fleet planning does

Regional fleet planners decide where each unit should be. They balance the fleet between branches as
demand moves, plan purchases and disposals with Fleet Management, and keep each branch's ready line
stocked with the classes its customers rent.

## 2. Weekly review

Every Monday the regional fleet planner reviews, for each branch: units on rent, units on the ready
line, units in the shop, reservations for the next two weeks, and demand turned away in the last week
(requests the counter couldn't fill). The planner decides which idle units to move and requests the
transfers.

## 3. Transfers

- A transfer moves a unit from one branch's fleet to another's. The receiving branch owns the unit from
  the day it arrives.
- Transfers are requested in the rental system by the regional fleet planner. Branch managers can ask
  for a transfer, but can't request one themselves.
- Prefer units that have been idle longest. Don't move a unit with an open work order.
- Received units go to the front of the receiving branch's ready line.

## 4. Purchases

- Purchase requests go through procurement as capital expenditure requests, with the business case:
  expected time and dollar utilization, and the demand turned away.
- New units are added to the fleet on the day they are received and inspected.

## 5. Disposals

- Units are proposed for disposal when repair costs or age make them uneconomic. The regional fleet
  planner proposes; Fleet Management approves.
- A unit stays in the fleet until it is sold.

## 6. Reporting

- Fleet Management publishes the fleet report each fiscal period, with time and dollar utilization by
  region and class, using FP&A's definitions.
- The fleet dashboard gives a daily view for planners. Use FP&A's period figures for reviews.

## 7. Substitutions

When a class is short, the counter can offer a substitute from the same category (see the equipment
guides). Planners should look at substitutions in the weekly review: frequent substitution means the
branch is short of the class.
"""

CUSTOMER_ONBOARDING = """\
# Customer setup and account applications

Owner: Credit. For counter staff, sales representatives and branch managers.

## 1. Cash customers

Homeowners and walk-in customers are set up with a cash account at the counter. They pay by card, with
a pre-authorization taken when the contract is written. No credit application is needed.

## 2. Account customers

- Contractors, industrial customers and government agencies may apply for an account with terms.
- The sales representative or the counter sends the credit application to Credit with the customer's
  trade references and, for government agencies, the agency's purchasing contact.
- Credit decides within two business days and sets the credit limit. Until then the customer rents on
  a cash account.

## 3. Job and site accounts

Customers who want separate invoices for each job can have job accounts under their main account. The
main account carries the credit limit; job accounts share it.

## 4. Subsidiaries and parent companies

When a customer belongs to a larger company that already has an account with us, Credit links the new
customer's main account to the parent company's account so that the credit limit and reporting roll up.

## 5. Government customers

- Government customers usually need a purchase order on every contract. Ask for it when the contract is
  written.
- Tax-exempt certificates are kept on file by Credit and must be renewed when they expire.

## 6. Duplicates

Before setting up a customer, search for an existing record by name, phone and address. If you find a
duplicate after setup, ask Credit to merge them; the duplicate is flagged as deleted, not removed.

## 7. Account changes

Changes to billing addresses, contacts and terms go through Credit. Sales representatives can request
changes but can't make them.
"""


# ---- Memos.

MEMOS = {
    "documents/ops-memo-2024-03-telematics-rollout.md": """\
# Branch operations memo: telematics on the fleet

From: VP Operations
To: All branch managers, regional fleet planners
Date: 2024-03-04

Over the next two fiscal quarters, Fleet Management is fitting telematics units to every powered unit
in the fleet over 10,000 lb, and to all aerial units.

Telematics reports engine hours, location and fault codes every 15 minutes. It will let dispatch find
units on large job sites, help the shop schedule preventive maintenance by actual hours, and warn us
when a unit leaves the area it was rented for.

What branches need to do:

- Let the installer have each unit for about two hours. Installers will book time with the yard lead.
- Don't remove or cover the telematics unit. If one is damaged, open a work order.
- Customers may ask about tracking. Tell them we use it for maintenance and to locate our equipment;
  the rental agreement already covers it.

Installation is finished region by region. The Gulf Coast region goes first, then Great Plains, Upper
Midwest, Mountain West, Prairie Provinces and Ontario.
""",
    "documents/ops-memo-2024-11-holiday-yard-hours.md": """\
# Branch operations memo: holiday yard hours

From: Director, Rental Operations
To: All branch managers
Date: 2024-11-18

Branches close on Thanksgiving Day (US branches), Christmas Day, Boxing Day (Canadian branches) and
New Year's Day. On Christmas Eve and New Year's Eve, counters close at 12:00.

- Post the holiday hours on the counter door and the branch web page by December 1.
- Remind customers with units out over the holidays to call in when they're finished as usual; the
  voicemail and the counter inbox are checked the next business morning.
- Keep one driver on call for storm response in regions under a winter storm warning.

Storm response branches (heaters, generators, light towers) may open on a holiday with the regional
VP's approval. Overtime is paid at the holiday rate.
""",
    "documents/ops-memo-2025-01-fuel-price-posting.md": """\
# Branch operations memo: posting fuel prices

From: Director, Rental Operations
To: All branch managers
Date: 2025-01-13
Effective: 2025-02-03

From the start of FY2025, the posted price per gallon (per litre in Canada) for fuel used on rentals is
set weekly by the regional office, not by each branch.

- The regional office emails the new price every Friday. Branches post it at the counter by Monday
  opening and update the rate card in the rental system.
- Fuel used is still measured at the return inspection, and billed at the price posted on the day the
  unit came back.
- Customers who return units with a full tank aren't charged for fuel.

Questions go to the regional office.
""",
    "documents/ops-memo-2025-10-winter-heat-program.md": """\
# Branch operations memo: winter heat program

From: VP Operations
To: Branch managers in Great Plains, Upper Midwest, Mountain West, Prairie Provinces and Ontario
Date: 2025-10-06

Heater demand starts early this year. To keep heaters available where they're needed:

- Regional fleet planners will move indirect-fired heaters to the branches with the most reservations
  each week from October 20 to March 31. Expect transfer requests on Mondays.
- Every heater goes out with a CO monitor and the ducting kit. Branches short of either should order
  from procurement now.
- Heater fuel service is offered on every heater contract this winter. Dispatch schedules fuel runs.

Branch managers should review heater reservations each Friday with the regional fleet planner.
""",
    "documents/ops-memo-2026-04-safety-stand-down.md": """\
# Branch operations memo: safety stand-down

From: VP Operations and Director, Environmental, Health and Safety
To: All employees
Date: 2026-04-13

After two recent incidents involving units shifting on trailers, every branch will hold a one-hour
safety stand-down on Wednesday, April 22, at the start of the shift.

The stand-down covers load securement: chain points, binder inspection, and re-checking the load after
the first few miles. Dispatch leads run the session using the material from the safety team.

No deliveries leave before the stand-down is complete. Tell customers with early deliveries that day
that their window will be an hour later.
""",
    "documents/ops-memo-2026-06-delivery-trip-charges.md": """\
# Branch operations memo: delivery trip charges

From: Director, Rental Operations
To: All branch managers, sales representatives
Date: 2026-06-01
Effective: 2026-07-06

Delivery and pickup trip charges are updated from the start of fiscal period 6 of FY2026:

| Trip | US branches | Canadian branches |
|---|---|---|
| Standard trip, within the branch's area | 175 USD | 235 CAD |
| Oversize trip (lowboy, permits) | 485 USD | 650 CAD |
| After-hours trip | 260 USD | 350 CAD |

Trip charges are a contract-level charge, one per trip, as before. Sales representatives may waive the
trip charge for accounts with a signed annual agreement.
""",
}


# ---- Ticket threads (adding to the six in documents.py).

TICKETS = {
    "TKT-2256": """\
# TKT-2256: Fuel charge on a returned generator

Status: Resolved
Requester: Credit analyst, Gulf Coast

**Requester, 2024-07-02:** A customer is disputing the fuel charge on a 45 kVA generator. They say the
tank was full when it came back. The invoice shows 22 gallons.

**Data team, 2024-07-02:** The return inspection on the line recorded 22 gallons used, entered by the
yard at Lake Charles. We can't tell from the warehouse whether the reading was right.

**Gulf Coast branch manager, 2024-07-03:** The yard checked the tank gauge, which was faulty. We've
fixed the gauge. Please credit the fuel charge.

**Credit analyst, 2024-07-03:** Credit note issued. Closing.

**Requester, 2024-07-08:** Follow-up: two more fuel disputes from the same yard this month. Can the data
team pull every generator return at Lake Charles since the gauge was replaced?

**Data team, 2024-07-09:** Pulled 31 returns since June 1 with the fuel used and the hour meter
readings. Four look high for the hours run; list attached for the branch manager to review.

**Gulf Coast branch manager, 2024-07-11:** Reviewed. Two were correct (the customers ran the units
overnight). Two were gauge errors and have been credited. The yard now dips the tank on every return
until the gauge has been checked by the shop.
""",
    "TKT-2367": """\
# TKT-2367: Which contract table should I use?

Status: Resolved
Requester: New analyst, FP&A

**Requester, 2024-12-02:** There are several tables that look like contracts in the warehouse:
`ord_hdr`, `ord_hdr_v2`, `stg_ord_hdr`, and a few backups. Which one is the real one?

**Data team, 2024-12-02:** `ord_hdr` is the contract header loaded from the rental system every night.
The `stg_` table is the staging load, the backups are snapshots, and `ord_hdr_v2` was built for a
migration project that was paused. See the data warehouse quick reference page.

**Requester, 2024-12-03:** Thanks, that helps.

**Requester, 2024-12-05:** Follow-up: the invoice tables have the same pattern (`inv_hdr`,
`inv_hdr_v2`, a staging table and backups). Same answer?

**Data team, 2024-12-05:** Yes. The table without a suffix is the nightly load from the rental system.
`inv_hdr_v2` dropped some columns for the same paused project. Don't build reports on it.

**Requester, 2024-12-09:** And the `fin_` and `fleet_` tables? Some have similar names.

**Data team, 2024-12-10:** Those are reporting tables built by Finance and Fleet Management over the
years. Some are maintained and some aren't; the catalog's tags and descriptions say which are which.
Ask the owner before relying on one.
""",
    "TKT-2390": """\
# TKT-2390: Locked out of the rental system

Status: Resolved
Requester: Counter, Calgary

**Requester, 2025-02-14:** I'm locked out after a password change and can't write contracts.

**IT service desk, 2025-02-14:** Account unlocked. Please use the self-service reset page next time;
it works from the counter terminal.

**Requester, 2025-02-14:** The reset page says my account is disabled, not locked.

**IT service desk, 2025-02-14:** Your account was disabled by the quarterly access review because your
manager hadn't confirmed it. We've asked your manager to confirm; it's re-enabled for now.

**Requester, 2025-02-14:** Working again. Thanks.
""",
    "TKT-2448": """\
# TKT-2448: Fleet dashboard utilization doesn't match the finance report

Status: Open
Requester: Fleet planner, Upper Midwest
Assignee: Data team

**Requester, 2025-06-09:** The fleet dashboard shows time utilization several points lower than the
number in FP&A's period report. Which one should I use for the regional review?

**Data team, 2025-06-10:** The dashboard and the finance report are built separately. We'll compare the
logic and come back to you.

**Requester, 2025-06-24:** Any update? The regional review is next week.

**Data team, 2025-06-25:** Still looking into it. We'll post here when we know more.

**Regional VP, Upper Midwest, 2025-07-01:** For the regional review, I'll use FP&A's number, since
that's what goes to the board. Please keep this ticket open until the dashboard and FP&A agree.

**Fleet planner, Mountain West, 2025-08-04:** Same issue in Mountain West: the dashboard is lower every
period. Adding myself to this ticket.

**Data team, 2025-08-05:** Noted. This is on our list for the next fiscal quarter.
""",
    "TKT-2503": """\
# TKT-2503: Rate card export for the pricing review

Status: Resolved
Requester: Pricing

**Requester, 2025-09-15:** Can we get the current rate card as a spreadsheet, all classes and both
currencies?

**Data team, 2025-09-15:** Attached. The rate card table keeps every version of each rate with its
effective dates; the export has only the rows in effect today.

**Requester, 2025-09-16:** Perfect, thank you.

**Requester, 2025-09-22:** One more: can we have the 2024 rates too, for comparison?

**Data team, 2025-09-22:** Attached, from the rows effective during 2024. Note that some classes had a
mid-year change; the export shows both rows with their dates.

**Requester, 2025-09-23:** Got it, thanks.
""",
    "TKT-2561": """\
# TKT-2561: Sudbury yard address change

Status: Resolved
Requester: Branch manager, Sudbury

**Requester, 2026-03-02:** We've moved to the new yard. The address on invoices is still the old one.

**Data team, 2026-03-03:** Invoice addresses come from the rental system's branch setup. We've asked
IT to update it; the change will show on invoices from tomorrow's run.

**Requester, 2026-03-05:** Confirmed, new invoices show the new address. Closing.

**Credit analyst, Ontario, 2026-03-09:** Customers who pay by cheque are still mailing to the old
address. Can we add a forwarding note to statements?

**Data team, 2026-03-09:** Statement text comes from the billing setup; IT has added a note for the
next three statement runs.
""",
}


def corpus() -> dict[str, tuple[str, str]]:
    """Relative path -> (knowledge-source kind, text) for the documents added by #17."""
    r = random.Random("tallgrass-corpus")
    docs: dict[str, tuple[str, str]] = {}
    rows = [b for b in branches() if b[0] != TRAINING_BRANCH]
    for region in REGIONS:
        slug = region[1].lower().replace(" ", "-")
        docs[f"documents/ops-branch-directory-{slug}.md"] = (
            "ops_page", _branch_directory(region, [b for b in rows if b[2] == region[0]], r))
    for slug, (title, cats) in _GROUPS.items():
        docs[f"documents/ops-equipment-guide-{slug}.md"] = ("ops_page", _equipment_guide(title, cats))
    for slug, text in [("dispatch-and-delivery", DISPATCH), ("counter-procedures", COUNTER),
                       ("yard-and-shop", YARD), ("safety-program", SAFETY),
                       ("data-warehouse-quick-reference", WAREHOUSE_GUIDE), ("month-end-close", MONTH_END),
                       ("sales-comp-plan-fy2026", SALES_COMP), ("rental-system-user-guide", RENTAL_SYSTEM_GUIDE),
                       ("fleet-planning-guide", FLEET_PLANNING), ("customer-setup", CUSTOMER_ONBOARDING)]:
        docs[f"documents/ops-{slug}.md"] = ("ops_page", text)
    for path, text in MEMOS.items():
        docs[path] = ("ops_memo", text)
    for tid, text in TICKETS.items():
        docs[f"documents/tickets/{tid}.md"] = ("ticket", text)
    return docs
