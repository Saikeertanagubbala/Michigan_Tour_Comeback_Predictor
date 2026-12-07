# Michigan Comeback Predictor.

`prior_mi_visits`: 	How many Michigan visits the artist made before this one
`months_since_prev_visit`:	Months since their last visit ended (blank on a first visit)
`past_return_rate`:	Share of their earlier visits that led to a return within 12 months
`regions_played_before`:	How many different regions their earlier visits were in
`main_region`:	Which of the 6 regions this visit was in
`shows_in_visit`:	How many Michigan shows were in this visit (2+ = multiple nights or cities)
`set_length`:	Songs per show this visit (blank if fewer than 5 were logged)
`is_festival`:	1 if "fest" is in the venue or tour name
`played_venue_before`:	1 if they played this exact venue on an earlier visit
`season`:	Season of the visit (replaces 12 month columns)
`log_listeners`:	Last.fm audience size, log-scaled
`plays_per_listener`:	How much each fan replays them
`top_genre`:	Genre bucket from Last.fm tags