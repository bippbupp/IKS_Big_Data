"""
generate_dataset.py
Generates a realistic 50 000-row housing dataset and returns CSV bytes.
Run standalone:  python generate_dataset.py
"""

import io
import numpy as np
import pandas as pd


def generate_housing_dataset(n_rows: int = 50_000, seed: int = 42) -> bytes:
    rng = np.random.default_rng(seed)

    cities = ['Moscow', 'Saint Petersburg', 'Novosibirsk', 'Yekaterinburg',
              'Kazan', 'Nizhny Novgorod', 'Chelyabinsk', 'Samara', 'Ufa', 'Rostov-on-Don']
    city_base = {
        'Moscow': 280_000, 'Saint Petersburg': 160_000, 'Novosibirsk': 90_000,
        'Yekaterinburg': 100_000, 'Kazan': 95_000, 'Nizhny Novgorod': 85_000,
        'Chelyabinsk': 75_000, 'Samara': 80_000, 'Ufa': 88_000, 'Rostov-on-Don': 90_000,
    }
    property_types = ['Apartment', 'House', 'Studio', 'Penthouse', 'Townhouse']
    conditions = ['Excellent', 'Good', 'Fair', 'Poor']

    city_col      = rng.choice(cities, n_rows)
    prop_type_col = rng.choice(property_types, n_rows, p=[0.55, 0.20, 0.15, 0.05, 0.05])
    rooms         = rng.integers(1, 7, n_rows)
    area          = np.round(rooms * rng.uniform(14, 22, n_rows) + rng.normal(0, 5, n_rows), 1)
    area          = np.clip(area, 18, 500)
    floor         = rng.integers(1, 26, n_rows)
    total_floors  = np.maximum(floor, rng.integers(3, 30, n_rows))
    year_built    = rng.integers(1960, 2024, n_rows)
    condition     = rng.choice(conditions, n_rows, p=[0.25, 0.45, 0.20, 0.10])
    has_parking   = rng.choice([0, 1], n_rows, p=[0.45, 0.55])
    has_elevator  = (total_floors >= 5).astype(int)
    distance_centre = np.abs(rng.normal(8, 5, n_rows))   # km
    distance_centre = np.round(np.clip(distance_centre, 0.3, 40), 2)

    cond_mult = {'Excellent': 1.20, 'Good': 1.00, 'Fair': 0.85, 'Poor': 0.65}
    type_mult = {'Apartment': 1.00, 'House': 1.15, 'Studio': 0.85, 'Penthouse': 1.80, 'Townhouse': 1.10}

    base_prices = np.array([city_base[c] for c in city_col])
    c_mult      = np.array([cond_mult[c] for c in condition])
    t_mult      = np.array([type_mult[t] for t in prop_type_col])
    age_factor  = 1 - (2024 - year_built) * 0.003
    dist_factor = 1 / (1 + 0.04 * distance_centre)

    price = (
        base_prices * area * t_mult * c_mult * age_factor * dist_factor
        + has_parking * 500_000
        + has_elevator * 200_000
        + rng.normal(0, 500_000, n_rows)
    )
    price = np.round(np.clip(price, 1_500_000, 200_000_000), -3).astype(int)

    # inject ~3 % missing values into some columns
    for col_arr in [area, floor, distance_centre]:
        mask = rng.random(n_rows) < 0.03
        col_arr = col_arr.astype(float)
        col_arr[mask] = np.nan

    df = pd.DataFrame({
        'id':               np.arange(1, n_rows + 1),
        'city':             city_col,
        'property_type':    prop_type_col,
        'rooms':            rooms,
        'area_sqm':         area,
        'floor':            floor.astype(float),
        'total_floors':     total_floors,
        'year_built':       year_built,
        'condition':        condition,
        'has_parking':      has_parking,
        'has_elevator':     has_elevator,
        'distance_centre_km': distance_centre,
        'price_rub':        price,
    })

    buf = io.BytesIO()
    df.to_csv(buf, index=False)
    return buf.getvalue()


if __name__ == '__main__':
    data = generate_housing_dataset()
    with open('housing_dataset.csv', 'wb') as f:
        f.write(data)
    print(f'Dataset generated: {len(data) // 1024} KB')
