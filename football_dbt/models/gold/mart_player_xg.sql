with shots as (
    select *
    from {{ ref('stg_shots') }}
)

select
    tournament,
    player,
    team,
    count(*) as total_shots,
    sum(is_goal) as goals,
    round(sum(statsbomb_xg), 3) as total_xg,
    round(sum(is_goal) - sum(statsbomb_xg), 3) as xg_overperformance,
    round(avg(distance_to_goal), 2) as avg_shot_distance
from shots
group by tournament, player, team
order by total_xg desc, total_shots desc    