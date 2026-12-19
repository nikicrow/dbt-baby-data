-- One row per observed event. Night sleep and bottle feeds are retained so
-- downstream labels can distinguish them from a quiet observation window.
with events as (
    select
        baby_id,
        sleep_block_id::text as event_id,
        case when is_night then 'night_sleep' else 'nap' end as event_type,
        block_start as start_time,
        block_end as end_time
    from {{ ref('fct_sleep_blocks') }}

    union all

    select
        baby_id,
        feeding_id::text,
        case when upper(feeding_type::text) = 'BREAST' then 'breastfeed' else 'other_feed' end,
        start_time,
        end_time
    from {{ ref('stg_feeding_sessions') }}

    union all

    select baby_id, diaper_id::text, 'nappy_change', event_time, null
    from {{ ref('stg_diaper_events') }}
)

select
    e.baby_id::text as baby_id,
    e.event_id,
    e.event_type,
    e.start_time,
    e.end_time,
    p.date_of_birth
from events e
inner join {{ ref('raw_baby_profiles') }} p on p.id = e.baby_id
where e.start_time is not null
