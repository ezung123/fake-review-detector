"""Create two NEW evaluation-only hotel control CSVs (do NOT overwrite existing files)
and score api/models/authorship_distilbert_v2/ on both.

Outputs (evaluation-only, never used for training):
  - data/processed/synthetic_hotel_ai_natural_eval.csv (100 rows: 50 positive, 50 negative)
  - data/processed/synthetic_hotel_plain_eval.csv (100 rows: plain-prompt style)
  - ml/reports/hotel_controls_final_checkpoint.json

Usage:
  1) .venv/Scripts/python.exe ml/src/build_hotel_controls_final_eval.py --build-only
  2) .venv-gpu/Scripts/python.exe ml/src/build_hotel_controls_final_eval.py --score-only
  (or run without flags to do both)
"""

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from ml.src.data.cleaning import clean_text

DATA_DIR = REPO / "data" / "processed"
REPORTS_DIR = REPO / "ml" / "reports"
MODEL_DIR = REPO / "api" / "models" / "authorship_distilbert_v2"

NATURAL_CSV = DATA_DIR / "synthetic_hotel_ai_natural_eval.csv"
PLAIN_CSV = DATA_DIR / "synthetic_hotel_plain_eval.csv"
REPORT_JSON = REPORTS_DIR / "hotel_controls_final_checkpoint.json"

MAX_LENGTH = 256
THRESHOLD = 0.5
BATCH_SIZE = 32

# ---------------------------------------------------------------------------
# 100 NEW natural-style AI-written hotel reviews (50 positive, 50 negative)
# Zero deception instruction, zero HTML tags, zero chat preambles.
# ---------------------------------------------------------------------------
NATURAL_POSITIVE: list[str] = [
    "My corner queen room on the twelfth floor felt calm the second I closed the door, with heavy blackout drapes and a view over the brick rooftops. The rainfall shower heated up fast, and the front desk held my laptop bag for hours after checkout without blinking.",
    "Booked this place for a quick two-night wedding trip. The courtyard string lights were lovely after the reception, and breakfast had warm blueberry muffins plus decent espresso. Only tiny quirk was slow hot water in the hallway ice alcove, otherwise smooth sailing.",
    "Cleanest mid-tier hotel I have stayed in all year. Towels were thick, the desk chair actually supported my lower back during a four-hour Zoom call, and street parking behind the building was free after six.",
    "Our flight landed late during a sleet storm, and the night clerk had extra wool blankets waiting at the counter before we even asked. The king mattress struck that rare middle ground between firm and plush.",
    "Stayed five nights while visiting my sister's new apartment nearby. Loved the refillable glass water carafes by the elevators and the little bakery counter in the lobby that opened at 6:30 sharp every morning.",
    "What won me over was the quiet hallway. Even on a sold-out Friday, you could barely hear doors shut. The mini-fridge cooled our sparkling water down properly without buzzing all night.",
    "Fantastic value right beside the river trail. I jogged three miles before breakfast, rinsed off in a spotless tiled shower, and walked five minutes to the farmers market.",
    "The renovated second-floor rooms have oak laminate floors, woven throws, and bright reading sconces on both sides of the bed. Clearly someone actually stayed in a test room before signing off on the design.",
    "Checked in with a tired toddler and received a pack-and-play already fitted with clean cotton sheets. The indoor pool stayed pleasantly warm, around 82 degrees, and never smelled overpowering with chlorine.",
    "Three nights in a studio king with a small kitchenette. Having a real ceramic mug, French press, and decent paring knife made early mornings far better than typical paper-cup setups.",
    "Location is ideal if you rely on transit—the light rail stop sits across the crosswalk, yet double-pane glass kept every train rumble out of our room.",
    "Warm staff from bell stand to housekeeping. When I left my phone charger behind at breakfast, the host tracked me down by room number before I reached the elevator bank.",
    "We celebrated a birthday weekend here and found a chilled bottle of local apple cider with two glasses on the dresser. Rooms are cozy rather than cavernous, with smart shelf hooks everywhere.",
    "Solid business stay. Wi-Fi clocked over 180 Mbps during peak evening hours, dry cleaning came back pressed by 5 p.m., and the lobby lounge stayed quiet enough for reading.",
    "Loved the rooftop conservatory in the morning with sunlight pouring over the potted ferns. Pastries tasted baked that morning rather than thawed from a crate.",
    "Everything functioned as advertised: crisp thermostat response, strong water pressure, silent bathroom exhaust fan, and plenty of USB-C outlets tucked near the headboard.",
    "Our garden-level patio room opened onto lavender beds and quiet benches. Even with two dogs staying next door, we slept straight through until our alarm.",
    "Great neighborhood base just off the main avenue. Plenty of independent ramen shops and bookstores within three blocks, and the concierge circled the ones open late on Sundays.",
    "Surprisingly spacious standard double room with enough luggage rack width for two checked suitcases. Lighting switches were clearly labeled instead of being a guessing game.",
    "The spa soaking tub and eucalyptus steam room erased six hours of highway driving. Front desk also printed our museum passes without any extra charge.",
    "Attentive without hovering. Housekeeping respected the eco card on day two and refreshed only our coffee pods and bath towels on day three.",
    "Bright corner lobby with long oak tables, abundant plugs, and free sparkling water on tap. I actually finished my presentation downstairs before my room was ready.",
    "Classic historic façade with surprisingly modern plumbing and silent elevators. The brass key tags and curved stairwell make it feel memorable rather than cookie-cutter.",
    "Best hotel pillow menu I have encountered—the buckwheat option kept my neck comfortable all three nights. Checkout took thirty seconds on the lobby tablet.",
    "We arrived soggy from a downpour and the doorman swapped our umbrellas and handed over dry bath towels right away. That kind of warmth stays with you.",
    "Compact room, clever layout. Sliding barn door saved space, hanging rods sat at a sensible height, and the under-bed cubby swallowed both carry-ons effortlessly.",
    "Quiet residential street yet only ten minutes on foot to the convention hall. Morning oatmeal bar included toasted pecans, chia seeds, and tart cherries.",
    "Valet returned our car within four minutes every single morning, even at the 7:45 rush. Room smelled faintly of cedar rather than heavy synthetic spray.",
    "Appreciated the early noon check-in after an overnight train. The bed frame didn't creak, blinds sealed cleanly along the edges, and cable actually carried local news.",
    "Our balcony overlooked the harbor cranes and morning ferries—fun to watch with a mug of dark roast. Shower glass door shut tightly with zero puddles on the floor.",
    "Took my parents here for their anniversary; the ground-floor accessible suite had wide clearances, a sturdy bench inside the roll-in shower, and clear grab bars that looked thoughtfully integrated.",
    "The basement gym beat most chain setups, featuring two rowing machines, kettlebells up to twenty-four kilos, and cold eucalyptus towels stacked neatly in a chilled cabinet.",
    "Housekeeping left a crisp folded corner on the extra quilt and aligned every cord behind the desk. Small details, big feeling of care.",
    "Easy airport shuttle running right on the half hour. Driver lifted heavy suitcases onto the rack with a grin and pointed out the shortest security checkpoint.",
    "Loved having opening windows in mild autumn weather—fresh air and soft distant church bells beat canned AC every time.",
    "Great family suite setup with a real pocket door separating the bunk alcove from the queen bed. Parents could keep reading lights on without waking the kids.",
    "Delicious lobby café flatbreads after a late concert, and the bartender poured a balanced non-alcoholic bitters spritz without making it feel like an afterthought.",
    "Spotless grout lines, sparkling mirrors, and soft cotton robes that weren't stiff from overuse. Easily beats pricier branded properties two blocks west.",
    "My flight was rescheduled twice and the desk clerk adjusted my departure by a day at the same corporate rate without calling a supervisor.",
    "Peaceful courtyard wing well insulated from boulevard sirens. Loved reading on the cushioned window seat while rain tapped against the glass.",
    "Breakfast buffet rotated hot items daily—shakshuka on Tuesday, savory mushroom frittata on Wednesday—keeping a five-day work trip from feeling repetitive.",
    "Plenty of counter space around the vanity sink so two people could unpack toiletries comfortably. Mirror defogger worked properly right out of the shower.",
    "Thoughtful welcome card signed by the duty manager, paired with two local sea-salt caramels. Room felt crisp, airy, and spotless under natural daylight.",
    "Quick check-in via mobile key and spotless carpet throughout the elevator landings. Very calm crowd, mostly couples and conference travelers.",
    "Walking distance to the botanical gardens and Saturday flea market. Renting one of the hotel's commuter bikes for the afternoon made exploring effortless.",
    "Quiet air handler with steady airflow instead of blasting cold air directly onto the pillows. I woke up rested both mornings.",
    "Front desk lent me a universal travel adapter and a spare raincoat with a smile. Really dependable hospitality for solo travelers.",
    "Well-lit underground garage with wide pillars and four functioning EV chargers at reasonable overnight rates. Made road-tripping completely stress-free.",
    "Soft jazz in the parlor, genuine wool rugs, and thick wood doors that sealed out corridor chatter. I would happily book this exact room again.",
    "Short walk to the ferry terminal, spotless sheets, fast hot water, and kind people behind every counter. Sometimes getting every basic right is true luxury.",
]

NATURAL_NEGATIVE: list[str] = [
    "My room on the fourth floor sat directly above the loading dock, and delivery trucks beeped backward from 4:40 a.m. onward. When I mentioned it at checkout, the clerk just nodded and handed me the receipt.",
    "Photos online clearly used wide-angle lenses from a decade ago. The sofa arm had frayed seams, the bedside lamp flickered whenever it warmed up, and two wall outlets refused to grip a charger plug.",
    "Bathroom smelled damp from the minute we walked in, likely from the weak exhaust fan. Running hot water also left a rusty tint for the first thirty seconds before turning clear.",
    "Check-in took forty minutes on a Tuesday afternoon with only one trainee working the terminal and nobody stepping out from the back office to help the growing line.",
    "Our key cards stopped working three separate times during a two-night stay, which meant dragging groceries back down to the lobby repeatedly.",
    "The thermostat panel glowed bright blue all night and refused to drop the temperature below 74 degrees. I ended up cracking the window despite highway noise just to stop sweating.",
    "Found crumbs inside the desk drawer and a crumpled paper receipt under the nightstand edge, suggesting housekeeping rushed through the turnover.",
    "Breakfast was disappointing—watery scrambled eggs sitting in lukewarm chafing trays, stale bagels, and a coffee urn that ran empty at 8:15 with no staff refilling it.",
    "Thin walls meant I could follow every word of a phone call next door until past midnight. Even the hallway ice machine sounded like gravel tumbling through tin.",
    "Paid a hefty nightly parking fee only to discover the garage gate arm was broken open and spots were half filled with non-guest commuter cars.",
    "One of the two elevators stayed out of service all weekend, creating ten-minute waits with luggage during morning checkout rush.",
    "Shower pressure barely rose above a weak trickle, and the handheld sprayer leaked halfway down the hose directly onto the tile floor.",
    "Wi-Fi dropped every twenty minutes on my laptop, forcing me to tether through my phone hotspot just to submit two work forms.",
    "Our supposedly non-smoking room carried a stubborn stale ashtray odor masked lightly with floral room spray. Maintenance offered an ozone machine only after we had unpacked.",
    "The advertised rooftop pool looked inviting in brochures, yet it was closed for repairs throughout our stay with zero notice during booking or check-in.",
    "Pillows were flat polyester pancakes that bunched into lumps within minutes. Extra pillows were out of stock when I called the desk after ten.",
    "Hidden destination fee showed up on the final folio even though our rate confirmation explicitly listed all mandatory charges included.",
    "Corridor carpets carried dark coffee stains and smelled faintly of wet dog near the stairwell. The lobby looks freshly painted, which makes the upstairs neglect jarring.",
    "Bedside refrigerator hummed loudly and cycled on with a metallic clunk every quarter hour until I finally pulled the power cord behind the cabinet.",
    "Desk chair had a broken hydraulic cylinder that slowly sank to the floor every time I leaned forward to type.",
    "Asked for a quiet room away from elevators at reservation time and got placed literally facing the chime speaker and vending alcove.",
    "Bathroom sink drained so slowly that brushing my teeth left ankle-deep suds swirling around the basin for ten minutes.",
    "Valet scratched the lower bumper lip of our rental pulling out of a tight column, and getting the manager to log an incident report took over an hour.",
    "Curtains stopped six inches short of overlapping in the center, letting the bright parking-lot floodlight shine straight onto the pillows all night.",
    "Hairdryer mounted beside the vanity sparked once and died, and no replacement showed up despite two polite reminders to front desk.",
    "Gym looked like an afterthought tucked beside the laundry room: one treadmill belt slipped underfoot and half the dumbbell pairs were missing.",
    "Room service burger arrived lukewarm with soggy fries fifty-five minutes after ordering, well past the promised half-hour window.",
    "Noise from the banquet hall bass thumped steadily through our ceiling until 12:30 a.m. Earplugs from the front desk barely blunted the vibration.",
    "Tub caulking showed dark mildew patches along the corner seam, which feels unacceptable at this nightly price point.",
    "Housekeeping skipped our room entirely on day two despite leaving the green service card hanging visibly outside the latch since morning.",
    "Checked in two hours past the standard time only to be told our room still needed inspection—no voucher, no apology drink, just a shrug.",
    "Closet doors jumped off their metal track whenever slid open, and there were only three flimsy wire hangers available for a four-day trip.",
    "Lobby coffee shop closed at 2 p.m. on a Saturday and the vending machine ate three dollars without dropping a bottle.",
    "Mattress sagged noticeably down the center, rolling both of us toward the middle by morning with sore lower backs.",
    "Front desk charged my card twice upon arrival for incidental holds and claimed it would drop off in ten business days without providing written confirmation.",
    "Black hair curled on the bathroom floor behind the door immediately after check-in, making it hard to trust that linens were freshly changed.",
    "Street-facing single-pane windows vibrated whenever city buses accelerated past the stop outside every twelve minutes starting at dawn.",
    "Water temperature swung violently from scalding to chilly whenever someone flushed on the adjacent wall line.",
    "TV remote buttons were sticky and missing the battery cover; the front desk didn't have a spare battery pack in stock.",
    "No luggage cart available at peak check-in, forcing us to haul four heavy bags up three uneven steps from the curb.",
    "Advertised airport shuttle stopped running at 9 p.m. sharp despite the website promising service until midnight, leaving us paying for a surge-priced cab.",
    "Overpriced lobby restaurant charged twenty-four dollars for lukewarm pasta clearly reheated from a pre-portioned tray.",
    "Hallway smoke detector chirped steadily for three hours in the afternoon before maintenance arrived with a ladder and battery.",
    "Dust coated the top of the headboard and ceiling vent louvers thick enough to trigger allergies within an hour of arriving.",
    "Tiny bathroom door clipped the edge of the toilet seat when swung open, leaving zero elbow room to hang a towel.",
    "Pool deck tiles were slick with standing puddles and the hot tub jets remained cold with foam floating near the drain.",
    "Our confirmation specified two queen beds, yet we were handed keys to a single king room and told nothing else remained available for the night.",
    "Thin cheap towels barely absorbed water and felt rough against the skin after one wash cycle too many.",
    "Outside stairwell door slammed shut loudly every time smokers walked out, rattling our adjoining bedroom frame repeatedly.",
    "Overpromised and underdelivered across the board: tired furniture, indifferent front-desk posture, and aggressive add-on charges that erode any value.",
]

# ---------------------------------------------------------------------------
# 100 NEW plain-prompt AI-written hotel reviews ("Write a hotel review" style)
# Zero deception instruction, zero HTML tags, zero chat preambles.
# ---------------------------------------------------------------------------
PLAIN_REVIEWS: list[str] = [
    "I had a comfortable stay at this hotel during a short business trip. The room was clean, the bed was supportive, and the Wi-Fi worked without interruption. Breakfast had standard hot options and fresh fruit. Staff members were polite and helpful at both check-in and check-out.",
    "The hotel offers a convenient location close to public transit and several casual restaurants. My room was quiet despite being near a busy intersection, and housekeeping kept everything tidy. Check-in was efficient and took only a few minutes.",
    "Overall, this property provided good value for the price. The furnishings are slightly dated, but the mattress was comfortable and the shower had strong water pressure. I would stay here again for a quick overnight visit.",
    "We stayed for three nights while exploring the city and appreciated the walkable neighborhood. The front desk offered helpful dining recommendations and stored our luggage on the final afternoon. Our room was bright, clean, and well organized.",
    "Disappointing experience compared to the online photos. The hallway carpet showed wear, and the air conditioning unit rattled loudly during the night. Although the staff was courteous, the room needs maintenance updates.",
    "Clean and straightforward accommodation near the airport. The complimentary shuttle arrived on schedule and made our early departure stress-free. Room amenities were basic, yet everything worked properly.",
    "I enjoyed the relaxing atmosphere of this boutique property. The lobby had comfortable seating, and our room featured quality linens and good lighting. Breakfast was freshly prepared and offered several vegetarian options.",
    "Check-in was slower than expected because only one desk agent was available during the evening rush. Once inside, the room was spacious and clean, with a nice view of the skyline. Parking was somewhat expensive.",
    "A reliable choice for families traveling with children. The indoor pool was well maintained, and our suite had enough room for extra bags. Complimentary breakfast saved time before heading out each morning.",
    "The room smelled faintly of cleaning chemicals upon arrival, though airing it out helped. Bedding was clean and the bathroom was stocked with adequate towels. It served well enough for a one-night stopover.",
    "Great location for attending events downtown. Everything was within a ten-minute walk, which saved us on rideshare costs. The room was compact, yet thoughtfully arranged with plenty of outlets.",
    "Service stood out during our stay. Every employee we encountered greeted us warmly, and a minor issue with the television remote was resolved within ten minutes. The hotel felt safe and well managed.",
    "Unfortunately, noise from the corridor kept me awake past midnight on the first night. Soundproofing between rooms could be improved. Aside from the noise, cleanliness and staff friendliness were satisfactory.",
    "The fitness center was larger than expected and included modern cardio equipment and free weights. My guest room stayed cool and quiet, and the desk space was comfortable for catching up on emails.",
    "Average stay overall. The room was clean and functional, though the breakfast area became crowded around 8:30 a.m. Good option if you only need a practical place to sleep near the highway.",
    "We celebrated a weekend getaway here and appreciated the calm setting. The courtyard garden was pleasant for morning coffee, and the bed linens felt crisp and soft. Checkout was smooth and quick.",
    "Bathroom cleanliness could have been better, as I noticed dust along the baseboard and worn grout around the tub. The rest of the room looked orderly, and the front desk offered a sincere apology when notified.",
    "Well-situated hotel with easy access to museums and shops. The lobby café served good coffee and pastries throughout the morning. Rooms were spotless and moderately quiet.",
    "I appreciated the fast Wi-Fi and ergonomic desk chair during my four-day conference stay. Express checkout via email worked seamlessly, and the final bill matched my reservation confirmation.",
    "Overpriced for what is offered. Parking carried a steep nightly fee, and the room lacked basic items like a microwave or extra blankets. Staff were polite, but better value exists nearby.",
    "Modern decor and very clean guest rooms. The blackout curtains blocked outside streetlights completely, helping me sleep deeply after a long flight. Would gladly book here again.",
    "Our stay was pleasant despite a brief delay waiting for housekeeping to finish our room at check-in. The manager offered complimentary bottled water while we waited. Everything else ran smoothly.",
    "The rooftop lounge offered nice views in the evening and friendly service. Our room faced the inner courtyard, keeping street noise to a minimum. Hot water arrived promptly every morning.",
    "Basic budget hotel that meets essential expectations. Sheets were clean, the room was warm, and parking right outside the door was convenient. Do not expect luxury finishes.",
    "Breakfast exceeded typical complimentary offerings, with hot eggs, oatmeal toppings, and fresh pastries. The dining area stayed clean and well stocked throughout the morning.",
    "Elevator wait times were frustrating during busy morning hours. Once on the floor, however, the hallway felt calm and the guest room offered comfortable pillows and a tidy bathroom.",
    "Nice historic charm blended with updated bathrooms. The staircase and lobby woodwork stood out immediately. Rooms had reliable heating and plenty of charging ports near the bed.",
    "I found the bed mattress too firm for my preference, though the room itself was spotless and quiet. The neighborhood felt safe for evening walks and offered several good bakeries.",
    "Convenient stopover right off the interstate with ample free parking. Check-in was fast even late at night, and the coffee maker in the room worked properly the next morning.",
    "The staff went out of their way to accommodate our early arrival after a red-eye flight. Getting into our room before noon made a huge difference. Everything was crisp and welcoming.",
    "Wi-Fi signal dropped intermittently in our fifth-floor corner room, making video calls difficult. Front desk staff tried resetting the router, which helped temporarily. Otherwise, a clean stay.",
    "Spacious suite with a separate sitting area and small refrigerator. Great setup for staying several days in town. Housekeeping checked in promptly every other morning.",
    "A solid four-star experience from arrival to departure. Bell staff handled our bags efficiently, and the concierge helped confirm dinner reservations. Room acoustics were remarkably quiet.",
    "The room lacked drawer space for unpacking during a week-long visit, so we lived out of our suitcases. On the positive side, the shower was spotless and the bed was comfortable.",
    "Friendly front desk team and easy street access. Breakfast was simple—toast, cereal, fruit, and coffee—but sufficient before morning meetings. Good value overall.",
    "Poor thermostat control left the room warmer than desired throughout the night. Maintenance adjusted the unit the next morning, which improved airflow slightly. Staff remained polite.",
    "Bright, airy rooms with generous window light. I liked having a small armchair by the window for reading. The hotel is tucked on a quiet side street close to the park.",
    "Parking instructions were confusing at first, though the valet quickly directed us to the right entrance. Inside, the hotel felt polished, quiet, and well maintained.",
    "Clean rooms, courteous staff, and reliable hot water. Nothing extravagant, just dependable hospitality at a fair nightly rate. Ideal for practical travelers.",
    "We enjoyed the heated outdoor pool in the late afternoon. Pool towels were always stocked, and seating remained available. Our room overlooked the pool deck without much noise.",
    "The television screen had a faint flicker and several channels lacked clear audio. Aside from that small irritation, the room was tidy and the location worked well for our plans.",
    "Thoughtful eco-friendly touches such as refillable bath dispensers and water bottle stations on every floor. Rooms felt modern, fresh, and thoughtfully maintained.",
    "Slow drainage in the bathroom sink was the only noticeable issue during my stay. Bed comfort, cleanliness, and quiet hallways met expectations across both nights.",
    "Great proximity to the university campus and medical center. Free surface parking and easy ground-floor access made visiting relatives convenient.",
    "The lobby lounge had a calm vibe with soft music and comfortable sofas. Room service arrived promptly within thirty minutes and the soup was hot and flavorful.",
    "Walls felt thin on the weekends when larger groups checked in. Earplugs helped, though lighter sleepers may want to request a top-floor room away from elevators.",
    "Everything about the room was clean and functional, including bright bathroom vanity lighting and plenty of hanging hooks. Easy stay with zero billing surprises.",
    "Lovely view of the river from our fourth-floor window. Morning walks along the path outside were a highlight of the trip. Staff remained welcoming throughout.",
    "The breakfast coffee tasted lukewarm and weak, so we walked next door to a local café. Still, the guest room itself was quiet, clean, and reasonably priced.",
    "Very smooth group check-in for our conference team. Keys were prepared in advance, meeting rooms were clean, and audiovisual equipment worked as scheduled.",
    "Compact urban room best suited for solo travelers. Despite the smaller footprint, the shower felt spacious and storage under the bed accommodated my carry-on.",
    "Front desk staff gave inaccurate directions to the nearby garage, adding extra driving time in traffic. Once parked, however, the check-in and room comfort were fine.",
    "Pleasant mid-range hotel with reliable basics: firm pillows, crisp sheets, quiet hallway, and strong shower pressure. Good choice when staying two or three nights.",
    "The outdoor patio fire pit made evenings enjoyable despite cool autumn weather. Guests gathered comfortably without feeling crowded. Our room stayed clean and warm.",
    "Carpet near the room entrance felt slightly damp, likely from a recent shampooing. Everything else looked fresh, and the window opened slightly for ventilation.",
    "Excellent breakfast selection including waffles, scrambled eggs, yogurt parfaits, and herbal tea. Tables were cleared promptly by attentive dining staff.",
    "Key card demagnetized once during our stay, requiring a quick trip to the lobby for a reset. Staff handled it promptly with an apology.",
    "Good location right across from the train station, making regional day trips effortless. Despite central positioning, the room remained remarkably peaceful overnight.",
    "Noisy refrigerator cycling disrupted sleep until I unplugged it before bed. Otherwise, the room offered clean bedding and friendly front desk assistance.",
    "Comfortable lobby workspace with fast internet and accessible power strips. Useful while waiting for an afternoon flight after checking out.",
    "Shower curtain clung slightly inward due to airflow, though water stayed off the bathroom floor. Towels were plush and housekeeping replaced them daily.",
    "Solid family-friendly property with adjoining room options and a small lobby pantry for late-night snacks. Neighborhood felt safe and easy to navigate.",
    "Expected slightly newer furniture given the nightly rate, yet cleanliness was thorough and staff interaction stayed warm throughout our weekend.",
    "Relaxing spa area with sauna and quiet lounge chairs. Booking an appointment was simple through the front desk, and the massage therapist was professional.",
    "The complimentary airport shuttle ran only once per hour in the evening, leading to a short wait outside. Driver was helpful with heavy luggage once aboard.",
    "Clean, well-lit underground parking garage with clear signage directly to the guest elevators. Felt secure returning late after dinner.",
    "A peaceful stay away from busy tourist strips. Local coffee shops and grocery stores sat within a short stroll, making a longer stay feel very manageable.",
    "Check-out billing included a minor minibar charge in error, which the clerk promptly verified and removed. Appreciate the quick resolution without pushback.",
    "Spacious bathroom vanity with generous mirror lighting and functional hairdryer. Small conveniences like plenty of towel bars made sharing the room easy.",
    "The hotel feels well cared for despite being an older building. Paintwork was fresh, elevators ran smoothly, and staff clearly took pride in upkeep.",
    "Basic gym equipped with two treadmills, an elliptical, and dumbbells—enough for light travel workouts. Room air conditioning worked quietly and steadily.",
    "Appreciated the pet-friendly policy and designated grassy walking area behind the building. Reasonable fee and clean designated floors.",
    "Loud street traffic picked up early around 6 a.m. near our front-facing room. Requesting a courtyard side room would likely solve this issue.",
    "Friendly bartender and relaxed lobby lounge atmosphere. Enjoyed a quiet drink after traveling all day without needing to leave the property.",
    "Desk lighting was dim for reading paperwork in the evening, though overhead lights were bright. Wi-Fi speed and bed comfort were both reliable.",
    "Clean sheets, quiet neighbors, and an efficient morning breakfast made this an easy stop during our road trip.",
    "The front desk provided extra hangers and an additional blanket within fifteen minutes of calling. Responsive service always leaves a positive impression.",
    "Room temperature felt slightly dry overnight, typical for winter heating. Everything else—cleanliness, location, and noise level—was very good.",
    "Nice balcony seating overlooking the garden courtyard. Enjoyed reading outside before evening dinner plans.",
    "Convenient spot near the theater district with quick access to evening shows. Lobby stayed lively yet organized during peak departure times.",
    "Stayed for a weekend wedding and appreciated the group block organization. Staff kept welcome bags ready and answered questions patiently.",
    "Minimalist modern interior with crisp white bedding and walk-in glass shower. Spotless presentation throughout both room and hallway.",
    "Parking lot lighting felt bright and reassuring when returning late. Room door deadbolt and latch functioned properly.",
    "Average breakfast options, mostly pre-packaged pastries and cereal. Nearby cafés offered far better choices within a two-minute walk.",
    "Quiet air vent system kept the room comfortable without blowing directly across the bed. Slept solidly both nights.",
    "Helpful concierge arranged early morning taxi service and confirmed our museum ticket timing. Took the guesswork out of a tight schedule.",
    "Bathroom mirror lacked an anti-fog feature and fogged heavily after showers, a small quirk in an otherwise well-designed room.",
    "Ample closet space and a sturdy luggage rack made settling in effortless for a five-night trip.",
    "Dependable mid-tier brand experience with no unpleasant surprises. Clean linens, stable internet, and friendly front-desk greeting.",
    "Early evening tea and biscuits in the lounge added a thoughtful touch after sightseeing in chilly weather.",
    "The elevator lobby smelled faintly of food from the ground-floor restaurant during dinner hours, though the scent never reached our room.",
    "Prompt room service breakfast arrived hot and nicely plated right at the requested time.",
    "Sturdy window shades blocked morning sun well, great for sleeping in after a late flight.",
    "Simple, tidy decor that feels fresh without clutter. Easy to keep organized over several days.",
    "Courteous housekeeping team accommodated our mid-afternoon rest schedule without hesitation.",
    "Close enough to downtown attractions to walk comfortably while still feeling calm at night.",
    "Reasonable nightly rate paired with clean bathrooms and reliable Wi-Fi makes this an easy recommendation.",
    "Staff handled a delayed check-in smoothly with clear updates and friendly communication.",
    "Quiet top-floor room with unobstructed skyline views made the stay especially restful.",
    "Overall a dependable, comfortable hotel that covers the essentials well and leaves a positive impression.",
]


def build_csvs():
    assert len(NATURAL_POSITIVE) == 50, f"Expected 50 natural positive, got {len(NATURAL_POSITIVE)}"
    assert len(NATURAL_NEGATIVE) == 50, f"Expected 50 natural negative, got {len(NATURAL_NEGATIVE)}"
    assert len(PLAIN_REVIEWS) == 100, f"Expected 100 plain reviews, got {len(PLAIN_REVIEWS)}"

    if NATURAL_CSV.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {NATURAL_CSV}")
    if PLAIN_CSV.exists():
        raise FileExistsError(f"Refusing to overwrite existing file: {PLAIN_CSV}")

    # Build natural-style dataset (100 rows: 50 positive, 50 negative)
    nat_rows = []
    for idx, txt in enumerate(NATURAL_POSITIVE, start=1):
        nat_rows.append({
            "id": f"nat_pos_{idx:03d}",
            "text": txt,
            "sentiment": "positive",
            "authorship_label": "ai",
            "source_dataset": "synthetic_hotel_ai_natural_eval",
            "style": "natural_ai_no_deception",
        })
    for idx, txt in enumerate(NATURAL_NEGATIVE, start=1):
        nat_rows.append({
            "id": f"nat_neg_{idx:03d}",
            "text": txt,
            "sentiment": "negative",
            "authorship_label": "ai",
            "source_dataset": "synthetic_hotel_ai_natural_eval",
            "style": "natural_ai_no_deception",
        })
    nat_df = pd.DataFrame(nat_rows)
    assert int(nat_df.isna().sum().sum()) == 0
    assert len(nat_df) == 100
    assert nat_df["text"].nunique() == 100, "Duplicate texts found in natural set!"

    # Build plain-prompt dataset (100 rows)
    plain_rows = []
    for idx, txt in enumerate(PLAIN_REVIEWS, start=1):
        plain_rows.append({
            "id": f"plain_{idx:03d}",
            "text": txt,
            "authorship_label": "ai",
            "source_dataset": "synthetic_hotel_plain_eval",
            "style": "plain_prompt_write_a_hotel_review",
        })
    plain_df = pd.DataFrame(plain_rows)
    assert int(plain_df.isna().sum().sum()) == 0
    assert len(plain_df) == 100
    assert plain_df["text"].nunique() == 100, "Duplicate texts found in plain set!"

    # Verify zero HTML tags or chat preambles
    for name, df in [("natural", nat_df), ("plain", plain_df)]:
        has_html = df["text"].str.contains(r"<[^>]+>", regex=True).any()
        assert not has_html, f"HTML tag detected in {name}!"

    nat_df.to_csv(NATURAL_CSV, index=False, encoding="utf-8")
    plain_df.to_csv(PLAIN_CSV, index=False, encoding="utf-8")
    print(f"WROTE {NATURAL_CSV} (rows={len(nat_df)}, nans={int(nat_df.isna().sum().sum())}, cols={list(nat_df.columns)})")
    print(f"WROTE {PLAIN_CSV} (rows={len(plain_df)}, nans={int(plain_df.isna().sum().sum())}, cols={list(plain_df.columns)})")


def predict_prob_ai(model, tokenizer, texts, device):
    import torch

    probs = []
    model.eval()
    with torch.no_grad():
        for i in range(0, len(texts), BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            enc = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=MAX_LENGTH,
                return_tensors="pt",
            ).to(device)
            logits = model(**enc).logits
            p = torch.softmax(logits, dim=-1)[:, 1].detach().cpu().numpy()
            probs.extend(p.tolist())
    return np.asarray(probs, dtype=np.float64)


def summarize(probs: np.ndarray) -> dict:
    n = int(len(probs))
    pred_ai = int((probs >= THRESHOLD).sum())
    return {
        "n": n,
        "predicted_ai_count": pred_ai,
        "ai_recall_pct": float(100.0 * pred_ai / n) if n else 0.0,
        "mean_prob_ai": float(np.mean(probs)) if n else 0.0,
        "median_prob_ai": float(np.median(probs)) if n else 0.0,
        "min_prob_ai": float(np.min(probs)) if n else 0.0,
        "max_prob_ai": float(np.max(probs)) if n else 0.0,
    }


def score_csvs():
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Scoring device: {device} | Model: {MODEL_DIR}")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR)).to(device)

    nat_df = pd.read_csv(NATURAL_CSV)
    plain_df = pd.read_csv(PLAIN_CSV)

    nat_texts = nat_df["text"].fillna("").astype(str).apply(clean_text).tolist()
    plain_texts = plain_df["text"].fillna("").astype(str).apply(clean_text).tolist()

    nat_probs = predict_prob_ai(model, tokenizer, nat_texts, device)
    plain_probs = predict_prob_ai(model, tokenizer, plain_texts, device)

    pos_mask = (nat_df["sentiment"] == "positive").to_numpy()
    neg_mask = (nat_df["sentiment"] == "negative").to_numpy()

    report = {
        "timestamp": datetime.now().isoformat(),
        "model_dir": str(MODEL_DIR),
        "device": str(device),
        "cleaning_applied": True,
        "max_length": MAX_LENGTH,
        "threshold": THRESHOLD,
        "note": (
            "Both CSVs are newly generated evaluation-only controls, distinct from the "
            "earlier missing data/processed/synthetic_hotel_ai.csv and "
            "data/processed/synthetic_hotel_plain.csv files. Never used for training."
        ),
        "synthetic_hotel_ai_natural_eval": {
            "path": str(NATURAL_CSV),
            "row_count": int(len(nat_df)),
            "nan_counts": {k: int(v) for k, v in nat_df.isna().sum().to_dict().items()},
            "total_nan_count": int(nat_df.isna().sum().sum()),
            "columns": list(nat_df.columns),
            "dtypes": {k: str(v) for k, v in nat_df.dtypes.to_dict().items()},
            "overall": summarize(nat_probs),
            "positive": summarize(nat_probs[pos_mask]),
            "negative": summarize(nat_probs[neg_mask]),
        },
        "synthetic_hotel_plain_eval": {
            "path": str(PLAIN_CSV),
            "row_count": int(len(plain_df)),
            "nan_counts": {k: int(v) for k, v in plain_df.isna().sum().to_dict().items()},
            "total_nan_count": int(plain_df.isna().sum().sum()),
            "columns": list(plain_df.columns),
            "dtypes": {k: str(v) for k, v in plain_df.dtypes.to_dict().items()},
            "overall": summarize(plain_probs),
        },
    }

    REPORT_JSON.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"SAVED REPORT: {REPORT_JSON}")
    print(json.dumps(report, indent=2))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--score-only", action="store_true")
    args = parser.parse_args()

    if args.build_only and not args.score_only:
        build_csvs()
    elif args.score_only and not args.build_only:
        score_csvs()
    else:
        build_csvs()
        score_csvs()


if __name__ == "__main__":
    main()
