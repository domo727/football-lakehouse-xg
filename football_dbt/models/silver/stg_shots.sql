with raw_events as (
    select *
    from read_parquet('../data/bronze/events_full.parquet')
)

select
    id as event_id,
    tournament,
    match_id,
    minute,
    second,
    team,
    player,
    x as shot_x,
    y as shot_y,
    sqrt(power(120.0 - x, 2) + power(40.0 - y, 2)) as distance_to_goal,
    abs(atan2(44.0 - y, 120.0 - x) - atan2(36.0 - y, 120.0 - x)) as shot_angle,
    coalesce(defenders_in_cone, 0) as defenders_in_cone,
    coalesce(defenders_within_3m, 0) as defenders_within_3m,
    coalesce(gk_dist_to_goal, 2.0) as gk_dist_to_goal,
    case when coalesce(shot_first_time, false) then 1 else 0 end as is_first_time,
    case when coalesce(shot_one_on_one, false) then 1 else 0 end as is_one_on_one,
    case when coalesce(shot_open_goal, false) then 1 else 0 end as is_open_goal,
    case when coalesce(under_pressure, false) then 1 else 0 end as is_under_pressure,
    play_pattern,
    shot_body_part,
    shot_technique,
    shot_type,
    shot_outcome,
    case when shot_outcome = 'Goal' then 1 else 0 end as is_goal,
    shot_statsbomb_xg as statsbomb_xg
from raw_events
where type = 'Shot'
  and x is not null
  and y is not null