import pandas as pd
from pathlib import Path

REVIEWS: list[str] = [
    # Batch 1 (1-20)
    "I stayed here for two nights during a business trip and had a very pleasant experience. The room was clean, the bed was comfortable, and the Wi-Fi worked reliably for video calls. Breakfast had good hot options, though the coffee could have been stronger. Overall, solid value for the price.",
    "Great location right near the train station and plenty of restaurants within walking distance. Check-in was quick and the front desk staff gave us helpful directions. The bathroom was a bit tight, but everything was spotless and well maintained.",
    "Disappointing stay overall. The hallway carpet looked stained, and the air conditioning unit rattled loudly whenever it kicked on. When I mentioned it at the desk, they offered extra earplugs instead of moving rooms. I would not book here again.",
    "This hotel exceeded my expectations for a mid-range property. The lobby felt bright and welcoming, the fitness center had modern treadmills, and housekeeping refreshed our towels without needing a reminder. Quiet at night despite facing the main road.",
    "Average hotel for a quick overnight stop. Nothing fancy, just a basic room with a decent shower and free parking. The walls are slightly thin so you can hear doors closing in the morning, but for one night it was fine.",
    "We booked a family suite for a weekend getaway and really enjoyed our time here. The kids loved the indoor pool, and the kitchenette made breakfast easy. Parking was a little pricey, which was the only downside.",
    "Check-in took nearly half an hour because only one person was working the desk during a busy Friday afternoon. Once we got to our room, though, it was spacious, quiet, and had a great view of the river. Mixed experience, mostly saved by the room itself.",
    "Clean, modern, and convenient. I appreciated the abundance of outlets near the bed and the blackout curtains that actually blocked the streetlights. Would happily stay here again on my next visit to the city.",
    "Unfortunately, our room smelled faintly of smoke even though the hotel is supposed to be non-smoking. The staff apologized and sprayed deodorizer, which helped a little, but it still lingered. The breakfast buffet was decent, at least.",
    "Lovely boutique hotel with lots of character. The rooms are thoughtfully decorated, the bedding feels high quality, and the complimentary evening tea in the lounge was a nice touch. Slightly more expensive than nearby chains, but worth it for a special weekend.",
    "Good budget option if you just need a clean place to sleep. The furniture shows a few scuffs, and there is no microwave in the room, yet the mattress was surprisingly comfortable and the shower had strong water pressure.",
    "The rooftop bar and lounge area are the highlights of this property. Our room was on the smaller side, which is typical for downtown, but it was quiet and well organized. Staff were friendly and attentive throughout our three-night stay.",
    "I had high hopes based on the photos, but the place feels overdue for a renovation. The elevator was slow, the grout in the shower looked worn, and the TV remote barely worked. Location is convenient, which is its main selling point.",
    "Fantastic stay from start to finish. Valet parking was seamless, our room was ready two hours early, and the concierge helped us get last-minute dinner reservations. Everything felt effortless and welcoming.",
    "Quiet, comfortable, and dependable. I travel frequently for work and appreciate hotels that get the basics right: fast internet, good desk lighting, hot water, and a calm atmosphere. This place checked every box.",
    "The hotel is right across from the convention center, which made my commute easy. My room was clean, though the mini-fridge hummed loudly enough that I unplugged it before sleeping. Room service arrived quickly and the pasta was surprisingly good.",
    "Not worth the nightly rate. While the lobby looks impressive, the rooms feel bare-bones and charge extra for everything, including bottled water and late checkout. You can find better value two blocks away.",
    "Warm hospitality and spotless rooms. We arrived late after a delayed flight, and the night auditor still greeted us with a smile and upgraded us to a quieter corner room. Those small gestures really make a difference.",
    "Decent stay with a few minor hiccups. Our key cards stopped working twice, requiring trips back down to the lobby, and the pool towels were out of stock in the afternoon. Otherwise, the room was comfortable and the breakfast area was tidy.",
    "A peaceful retreat after long days of sightseeing. The courtyard garden is lovely for morning coffee, and the neighborhood feels safe and walkable. I would definitely recommend this hotel to couples or solo travelers.",
]

REVIEWS.extend([
    # Batch 2 (21-40)
    "Stayed one night before an early flight and appreciated the reliable airport shuttle. The shuttle runs every twenty minutes starting at 4:30 a.m. Room was basic but quiet, and blackout shades worked well.",
    "The rooms are spacious and nicely updated, with hardwood floors instead of old carpeting. Breakfast had fresh fruit, oatmeal, and eggs, though seating gets crowded around 8:30 a.m. Overall a very good stay.",
    "Poor soundproofing ruined our sleep. We could hear footsteps from the room above and traffic from the highway all night. The bed itself was fine, and the staff was polite, but I need a quieter hotel.",
    "Everything about this hotel felt thoughtfully designed. There is plenty of luggage space, hooks in the bathroom, and a comfortable armchair by the window. Housekeeping did a wonderful job keeping everything fresh.",
    "Okay for a short stay, though nothing memorable. The lobby coffee was lukewarm and the gym only had two bikes and a rack of dumbbells. On the plus side, check-out was fast and there were no surprise fees.",
    "We chose this hotel for its beachfront access and were not disappointed. Waking up to ocean views from the balcony was wonderful, and beach chairs were included in the resort fee. Dining options on-site were good, if a bit pricey.",
    "Cleanliness was a real issue during my visit. I found hair in the bathtub and dust along the baseboards. After requesting a reclean, things improved, but it left a bad first impression for a four-star property.",
    "Friendly service and an unbeatable location near museums and cafes. Our room faced an inner courtyard, so it was whisper quiet at night. The shower had great pressure and plenty of hot water.",
    "Great value for families. The complimentary breakfast saved us a lot of time and money, and the waffle maker was a hit with everyone. Rooms are straightforward and clean.",
    "I stayed in a king suite for four nights while attending a workshop. The workspace had an ergonomic chair and strong Wi-Fi, which made catching up on emails easy. Laundry facilities on the third floor were a nice bonus.",
    "Overpriced for what you get. The room felt cramped, the sink drained slowly, and parking cost forty dollars per night. Staff were courteous, yet the property needs better upkeep.",
    "Such a charming historic hotel! High ceilings, vintage moldings, and a gorgeous staircase in the main hall. Modern comforts like USB ports and fast Wi-Fi were blended in nicely without losing the classic vibe.",
    "Our stay was smooth and comfortable. The front desk held our bags for six hours after checkout so we could explore the city hands-free. Little conveniences like that make me want to return.",
    "Nothing special, just a standard chain hotel off the interstate. Clean sheets, working TV, and a quiet hallway. Exactly what you expect for a road-trip stopover.",
    "The spa and heated pool made this weekend feel like a true getaway. My massage was relaxing, and the lounge had herbal tea and fresh fruit afterward. Rooms are quiet and plush.",
    "Check-in was rocky because they could not find our reservation at first, even with a confirmation number. It took twenty minutes to sort out, though the manager comped our parking to apologize. The room itself was clean and comfortable.",
    "Bright, airy rooms with large windows and comfortable pillows. I loved the neighborhood bakery right next door. Would gladly stay here again when visiting friends in town.",
    "The air conditioning struggled to cool the room below 75 degrees, making it stuffy at night. Maintenance came up to reset the thermostat, which helped briefly. Otherwise, the staff tried their best and breakfast was decent.",
    "Solid four-star experience. Immaculate lobby, attentive bellhops, and a quiet room on a high floor. The mattress was on the firmer side, which suited me well.",
    "Convenient location near the university campus. Easy street-level access, ample parking, and clean, functional rooms. Not luxurious, but reliable and fairly priced.",
])

REVIEWS.extend([
    # Batch 3 (41-60)
    "We had a great time here during the holidays. The lobby fireplace and warm cider in the evening made it feel cozy. Our room was clean, warm, and had plenty of extra blankets.",
    "Terrible Wi-Fi made it almost impossible to get any work done. Even basic web pages timed out in the evening. When I asked the front desk, they said the signal is weaker on the fifth floor. Unacceptable for a business hotel.",
    "Comfortable beds, spotless linens, and a very quiet floor. I slept better here than I usually do away from home. The express checkout via text message was super convenient.",
    "The hotel has a great location for theatergoers, just two blocks from the main venues. Our room was compact but smartly laid out, with a walk-in shower and good lighting at the mirror.",
    "Breakfast was underwhelming—mostly packaged pastries and watered-down juice. The room itself was clean and spacious, though, so if you plan to eat out in the neighborhood, it is a decent base.",
    "I appreciated the pet-friendly policy and the small grassy area outside for walking my dog. There was a reasonable pet fee, and they even left a water bowl and treat bag in the room.",
    "Elevator wait times were frustratingly long during morning checkout hours because one of the two elevators was out of service. Otherwise, the room was pleasant and the view of the skyline was nice.",
    "Very relaxing stay. The balcony overlooked the harbor, and watching the boats in the morning with a cup of coffee was unforgettable. Staff were warm without being intrusive.",
    "Plain and functional. The room could use a fresh coat of paint, and the pillows were a bit flat, yet everything was clean and the neighborhood felt safe for evening walks.",
    "Exceptional service at the concierge desk. They arranged a reliable car service for our early morning tour and recommended a fantastic local restaurant we never would have found on our own.",
    "Our room was right next to the ice machine, which was noisy late at night. If you book here, ask for a room away from the elevators and ice alcove. The rest of the hotel was tidy and well run.",
    "Loved the eco-friendly touches, like refillable bath amenities and filtered water stations on every floor. Saved us from buying plastic water bottles all weekend. Room was crisp, modern, and comfortable.",
    "A solid, no-nonsense business hotel. Desk chair was actually comfortable for a two-hour meeting, coffee maker worked properly, and dry cleaning came back on time.",
    "The photos online made the pool look much larger than it actually is. In person, it is tiny and crowded with kids. Still, our guest room was clean and the bed was comfortable.",
    "We celebrated our anniversary here and were pleasantly surprised by a handwritten welcome note and two chocolates waiting in the room. Thoughtful hospitality and a spotless suite.",
    "Checking out was a hassle because an incorrect minibar charge appeared on my bill. It took fifteen minutes for the clerk to verify housekeeping logs and remove it. Aside from that billing hiccup, the stay was fine.",
    "Great midtown spot with easy subway access right on the corner. Rooms are quiet once you close the heavy window curtains. Good value compared to neighboring properties.",
    "The shower temperature fluctuated unpredictably from hot to lukewarm during my morning shower. Everything else—bedding, cleanliness, front desk friendliness—was above average.",
    "Bright, clean, and family-friendly. The adjoining rooms worked well for traveling with grandparents, and the lobby market had handy snacks late at night.",
    "Not a luxury hotel, nor does it pretend to be. It is clean, affordable, and five minutes from the highway. Exactly what we needed on a cross-country drive.",
])

REVIEWS.extend([
    # Batch 4 (61-80)
    "Wonderful breakfast buffet with made-to-order omelets and fresh berries. The dining room staff kept tables cleared quickly. Our room was equally well cared for and smelled fresh.",
    "The room lacked adequate storage for a five-day stay—just a tiny closet with four hangers and no dresser drawers. Living out of a suitcase got annoying, though the bed and bathroom were nice.",
    "Quiet, upscale atmosphere without feeling stuffy. The bartender in the lobby lounge mixed a great old fashioned, and the live acoustic guitar on Friday evening was a pleasant surprise.",
    "Very disappointed by the street noise. Even on the fourth floor, sirens and garbage trucks woke us up before dawn. Earplugs were provided on the nightstand, which tells me this is a known issue.",
    "Clean, comfortable, and thoughtfully stocked. Having both a Keurig and a mini-fridge made mornings effortless. Housekeeping came at a reasonable hour and respected the Do Not Disturb sign.",
    "We stayed here for a wedding block and everything ran smoothly. The shuttle to the venue was punctual, and the staff handled dozens of guests checking in at once with patience and humor.",
    "Just okay. The lobby looks recently renovated, while the guest floors still have old wallpaper and scuffed baseboards. Perfectly fine for a one-night stay if you get a good rate.",
    "Incredible views from the upper floors and a super comfy king bed. Room service breakfast arrived hot within twenty-five minutes. Would definitely book again for a special occasion.",
    "There was a noticeable musty odor when we first walked in, likely from high humidity. Turning on the fan helped clear the air after an hour. Staff was polite when we mentioned it at checkout.",
    "Super convenient for visiting the medical center nearby. Quiet halls, comfortable seating in the lobby, and a calm, respectful environment for guests resting after appointments.",
    "I liked the modern minimalist design of the rooms, though the glass bathroom door offered very little privacy for two people sharing. Great rainfall shower and comfortable linens, though.",
    "Fast check-in, spotless room, and genuinely helpful staff. When I realized I forgot my phone charger, the front desk lent me one from their lost-and-found box for the weekend.",
    "The hotel restaurant was closed for private events both nights of our stay, which was frustrating since we picked the hotel for on-site dining. Room was clean and comfortable, at least.",
    "Great weekend stay! Walking distance to the waterfront, plenty of cafes nearby, and a cozy bed to return to at night. Parking garage underneath the building was easy to navigate.",
    "Housekeeping skipped our room on the second day even though we left the sign off the door before 9 a.m. A quick call to the desk got us fresh towels within ten minutes.",
    "Spacious suite with a separate living area and sofa bed. Worked wonderfully for two adults and two teenagers who needed a little breathing room. Breakfast area was clean and well stocked.",
    "The mattress sagged noticeably in the middle, leaving me with a stiff back in the morning. Everything else about the hotel was fine, so it is a shame the bed was worn out.",
    "Cozy, quiet, and immaculately clean. Loved the heated bathroom floor and plush bathrobes. Felt like a real treat after a long week of travel.",
    "Good location near shopping and restaurants, though valet-only parking adds up quickly. Room was quiet, dark at night, and had reliable hot water.",
    "Friendly front desk, clean common areas, and a straightforward setup. No complaints at all for the reasonable price we paid.",
])

REVIEWS.extend([
    # Batch 5 (81-100)
    "We booked last minute and got a great rate. The room was surprisingly large, with a small balcony overlooking the park. A very pleasant surprise.",
    "The check-in kiosk was confusing and nobody was around to assist for ten minutes. Once a staff member arrived, she fixed the key issue quickly. Room was clean but small.",
    "Outstanding cleanliness and attention to detail. Even the remote control had a sanitized sleeve, and the bathroom fixtures gleamed. Felt very comfortable staying here.",
    "Loud hallway conversations at 2 a.m. woke us up, and the front desk took a while to answer the phone. Aside from the noise incident, the room was clean and comfortable.",
    "Loved the complimentary bike rentals! Riding along the river path in the morning was the best part of our trip. The room was comfortable and had good air conditioning.",
    "Basic accommodations with zero frills. Fine if you just need a shower and a bed for a night, though I would pick somewhere nicer for a longer vacation.",
    "The hotel smells faintly of fresh eucalyptus in the lobby, creating a calm vibe right as you walk in. Rooms are spacious, well lit, and have wonderfully soft towels.",
    "Slow internet and an awkward desk layout made remote work frustrating. The bed was comfortable and the location was lively, so it is better suited for leisure travelers.",
    "Everything worked as expected: hot shower, quiet AC, crisp sheets, and fast elevator. Staff offered helpful tips for getting around by bus.",
    "A bit worn around the edges—chipped paint on the bathroom door and a wobbly desk chair—but the sheets were spotless and the price was hard to beat for downtown.",
    "Fantastic boutique experience. Locally roasted coffee in the room, curated artwork in the halls, and super attentive service. Will definitely be back.",
    "Our flight got in early, and they let us store our luggage and use the lounge while our room was prepared. When we checked in, the room was spotless and peaceful.",
    "Parking is tight in the underground garage, especially for larger SUVs. Inside, though, the hotel is modern, clean, and very quiet at night.",
    "The complimentary evening reception with wine and cheese was a lovely perk after a long day of meetings. My room was clean, modern, and comfortable.",
    "I would not recommend the ground-floor rooms near the lobby—too much foot traffic early in the morning. Request an upper floor if you stay here.",
    "Really enjoyed our stay. The bed was plush, the neighborhood felt vibrant yet safe, and the breakfast pastries tasted fresh from a local bakery.",
    "Cleanliness was hit or miss: the bedroom looked great, but the coffee mugs had dried water spots and the bathroom mirror had streaks. Staff was polite at checkout.",
    "Great spot for a weekend concert trip. Ten-minute walk to the venue, easy late-night return, and comfortable pillows for sleeping in the next morning.",
    "Solid mid-tier hotel with reliable service. Nothing flashy, yet every aspect of the stay—from check-in to breakfast—was smooth and stress-free.",
    "Peaceful, clean, and well priced. The courtyard seating area was great for reading in the afternoon, and the front desk staff always greeted guests warmly.",
])


def main():
    assert len(REVIEWS) == 100, f"Expected 100 reviews, got {len(REVIEWS)}"
    df = pd.DataFrame(
        {
            "row_id": [f"plain_{i:03d}" for i in range(len(REVIEWS))],
            "text": REVIEWS,
            "source_dataset": "synthetic_hotel_plain",
            "authorship_label": "ai",
            "is_synthetic": True,
            "prompt_style": "Write a hotel review",
        }
    )
    assert len(df) == 100
    assert df.isna().sum().sum() == 0, "Found NaN values"
    assert df["text"].duplicated().sum() == 0, "Found duplicate texts"
    assert df["row_id"].duplicated().sum() == 0, "Found duplicate row_ids"

    out_path = Path(__file__).resolve().parents[2] / "data" / "processed" / "synthetic_hotel_plain.csv"
    df.to_csv(out_path, index=False)
    print(f"Saved {len(df)} rows to {out_path}")
    print(f"Columns: {list(df.columns)}")
    print(f"NaNs: {int(df.isna().sum().sum())} | Duplicates: {int(df['text'].duplicated().sum())}")


if __name__ == "__main__":
    main()
