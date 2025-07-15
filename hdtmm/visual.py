import hdtmm.model
import matplotlib.patches
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np


def _get_center_spread(vardef, params):
    if vardef[0] == 'R':
        return (params[1][0], np.sqrt(params[1][1]))
    elif vardef[0] == 'PR':
        k = params[1][1]
        theta = params[1][2]
        return (k*theta, np.sqrt(k)*theta)
    elif vardef[0] == 'O':
        return (params[1][0], np.sqrt(params[1][1]))
    else:
        print('Not for categorical')


def circles(m, var1, var2):
    var1def = m.model_def[var1]
    var2def = m.model_def[var2]

    min_p = np.min(1 - m.params[0])
    max_p = np.max(1 - m.params[0])

    fig, ax = plt.subplots()
    for c0 in range(m.M):
        p = 1 - m.params[0][c0]
        (centerX, spreadX) = _get_center_spread(var1def, m.params[1 + c0][var1])
        (centerY, spreadY) = _get_center_spread(var2def, m.params[1 + c0][var2])
        clr = (p - min_p)/(max_p - min_p)
        #ax.add_patch(matplotlib.patches.Ellipse((centerX, centerY), spreadX, spreadY, color=str(p)))
        ax.add_patch(matplotlib.patches.Ellipse((centerX, centerY), spreadX, spreadY, color=str(clr), alpha=0.5))
        
    ax.autoscale_view()
    #ax.set_aspect('equal', adjustable='box')
    plt.xlabel(var1)
    plt.ylabel(var2)
    plt.grid()
    mappable = plt.cm.ScalarMappable(cmap='gray_r')
    #mappable.set_array([0, 1])
    mappable.set_array([np.min(m.params[0]), np.max(m.params[0])])
    cax = fig.add_axes([1, 0.25, 0.05, 0.5])
    fig.colorbar(mappable, cax=cax)
    #plt.tight_layout()

