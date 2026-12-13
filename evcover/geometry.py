"""Great-circle coverage using unit-sphere chord distance."""
import numpy as np
from scipy.sparse import csc_matrix
from scipy.spatial import cKDTree

EARTH = 6371.0088

def xyz(latlon):
    lat,lon=np.radians(np.asarray(latlon)).T
    return np.column_stack((np.cos(lat)*np.cos(lon),np.cos(lat)*np.sin(lon),np.sin(lat)))

def chord(km):
    return 2*np.sin(km/(2*EARTH))

def coverage(demand, cand, radius):
    n,m=len(demand),len(cand)
    if not m or not n:
        return csc_matrix((n,m))
    groups=cKDTree(demand).query_ball_point(cand,chord(radius))
    row=np.concatenate([np.array(x,dtype=int) for x in groups])
    col=np.repeat(np.arange(m),[len(x) for x in groups])
    return csc_matrix((np.ones(len(row)),(row,col)),shape=(n,m))
