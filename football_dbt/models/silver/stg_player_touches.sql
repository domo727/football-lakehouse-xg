select
    tournament,
    match_id,
    team,
    player,
    type as event_type,
    x,
    y
from read_parquet('../data/bronze/events_full.parquet')
where player is not null
  and x is not null
  and y is not null
  and type in ('Pass', 'Carry', 'Ball Receipt*', 'Shot', 'Dribble')