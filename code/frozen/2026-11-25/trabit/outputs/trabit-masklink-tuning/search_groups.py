from search import search, ent, robust

def trials():
    cfg=dict(robust, edges=[450,750,950,1200,1400],entropy=dict(ent,activity_bins=8,smooth=2,history=1023))
    for key,conditions in [
            ('spread',[('spread',[64,200,520,850])]),
            ('zeros',[('zeros',[2,4])]),
            ('temporal',[('temporal',[25,90,240,600])]),
            ('guide',[('guide',[25,75,200,480])]),
            ('prior',[('prior_intensity',[400,700,950,1200,1400])]),
            ('spread-temporal',[('spread',[64,240,750]),('temporal',[45,180])]),
            ('zeros-guide',[('zeros',[2]),('guide',[35,130,330])]),
            ('spread-guide',[('spread',[64,240,750]),('guide',[35,130,330])]),
            ('spread-prior',[('spread',[64,240,750]),('prior_intensity',[600,960,1200])]),
            ('spread-direction',[('spread',[64,240,750]),('direction',[35,130,330])]),
            ('spatial-guide',[('spatial',[40,140,350]),('guide',[35,130,330])]),
            ('spread-prior-edge',[('spread',[64,240,750]),('prior_edge',[15,65,160])])]:
        yield key,dict(cfg,condition=conditions)

if __name__=='__main__':
    search(list(trials()),'validation-groups.json')
