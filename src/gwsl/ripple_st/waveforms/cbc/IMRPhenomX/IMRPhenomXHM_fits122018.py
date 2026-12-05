"""IMRPhenomXHM release 122019 (fits version 122018) amplitude parameter-space fits.

Generated from LALSimIMRPhenomXHM_{inspiral,intermediate,ringdown}.c (case 122018 blocks; do not edit by hand).
Each function takes ``w``, a mapping with the LAL pWF fields eta, chiPNHat, dchi, STotR, chi1L, chi2L.
"""

import jax.numpy as jnp


def pow(a, b):
    return a**b


sqrt = jnp.sqrt
fabs = jnp.abs
exp = jnp.exp
log = jnp.log

def Insp_Amp_21_iv1(w):
    """IMRPhenomXHM_Insp_Amp_21_iv1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    S2 = pow(S,2)
    noSpin = sqrt(1.-4.*eta)*(0.037868557189995156 + 0.10740090317702103*eta + 1.963812986867654*eta2 - 16.706455229589558*eta3 + 69.75910808095745*eta4 - 98.3062466823662*eta5)
    eqSpin = sqrt(1.-4.*eta)*S*(-0.007963757232702219 + 0.10627108779259965*eta - 0.008044970210401218*S + eta2*(-0.4735861262934258 - 0.5985436493302649*S - 0.08217216660522082*S2))
    uneqSpin = -0.257787704938017*w["dchi"]*eta2*(1. + 8.75928187268504*eta2) - 0.2597503605427412*w["dchi"]*eta2*S
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_21_iv2(w):
    """IMRPhenomXHM_Insp_Amp_21_iv2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    S2 = pow(S,2)
    noSpin = sqrt(1.-4.*eta)*(0.05511628628738656 - 0.12579599745414977*eta + 2.831411618302815*eta2 - 14.27268643447161*eta3 + 28.3307320191161*eta4)
    eqSpin = sqrt(1.-4.*eta)*S*(-0.008692738851491525 + eta*(0.09512553997347649 + 0.116470975986383*S) - 0.009520793625590234*S + eta2*(-0.3409769288480959 - 0.8321002363767336*S - 0.13099477081654226*S2) - 0.006383232900211555*S2)
    uneqSpin = -0.2962753588645467*w["dchi"]*eta2*(1. + 1.3993978458830476*eta2) - 0.17100612756133535*w["dchi"]*eta2*S*(1. + 18.974303741922743*eta2*delta)
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_21_iv3(w):
    """IMRPhenomXHM_Insp_Amp_21_iv3 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    S2 = pow(S,2)
    noSpin = sqrt(1.-4.*eta)*(0.059110044024271766 - 0.0024538774422098405*eta + 0.2428578654261086*eta2)
    eqSpin = sqrt(1.-4.*eta)*S*(-0.007044339356171243 - 0.006952154764487417*S + eta2*(-0.016643018304732624 - 0.12702579620537421*S + 0.004623467175906347*S2) - 0.007685497720848461*S2)
    uneqSpin = -0.3172310538516028*w["dchi"]*(1. - 2.9155919835488024*eta2)*eta2 - 0.11975485688200693*w["dchi"]*eta2*S*(1. + 17.27626751837825*eta2*delta)
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_33_iv1(w):
    """IMRPhenomXHM_Insp_Amp_33_iv1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    eta2 = pow(eta,2)
    S2 = pow(S,2)
    noSpin = (sqrt(1.-4.*eta)*(-0.056586690934283326 - 0.14374841547279146*eta + 0.5584776628959615*eta2))/(-0.3996185676368123 + eta)
    eqSpin = sqrt(1.-4.*eta)*S*((0.056042044149691175 + 0.12482426029674777*S)*S + eta*(2.1108074577110343 - 1.7827773156978863*S2) + eta2*(-7.657635515668849 - 0.07646730296478217*S + 5.343277927456605*S2))
    uneqSpin = 0.45866449225302536*w["dchi"]*(1. - 9.603750707244906*eta2)*eta2
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_33_iv2(w):
    """IMRPhenomXHM_Insp_Amp_33_iv2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    eta6 = pow(eta,6)
    S2 = pow(S,2)
    noSpin = sqrt(1.-4.*eta)*(0.2137734510411439 - 0.7692194209223682*eta + 26.10570221351058*eta2 - 316.0643979123107*eta3 + 2090.9063511488234*eta4 - 6897.3285171507105*eta5 + 8968.893362362503*eta6)
    eqSpin = sqrt(1.-4.*eta)*S*(0.018546836505210842 + 0.05924304311104228*S + eta*(1.6484440612224325 - 0.4683932646001618*S - 2.110311135456494*S2) + 0.10701786057882816*S2 + eta2*(-6.51575737684721 + 1.6692205620001157*S + 8.351789152096782*S2))
    uneqSpin = 0.3929315188124088*w["dchi"]*(1. - 11.289452844364227*eta2)*eta2
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_33_iv3(w):
    """IMRPhenomXHM_Insp_Amp_33_iv3 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    eta6 = pow(eta,6)
    S2 = pow(S,2)
    noSpin = sqrt(1.-4.*eta)*(0.2363760327127446 + 0.2855410252403732*eta - 10.159877125359897*eta2 + 162.65372389693505*eta3 - 1154.7315106095564*eta4 + 3952.61320206691*eta5 - 5207.67472857814*eta6)
    eqSpin = sqrt(1.-4.*eta)*S*(0.04573095188775319 + 0.048249943132325494*S + eta*(0.15922377052827502 - 0.1837289613228469*S - 0.2834348500565196*S2) + 0.052963737236081304*S2)
    uneqSpin = 0.25187274502769835*w["dchi"]*(1. - 12.172961866410864*eta2)*eta2
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_32_iv1(w):
    """IMRPhenomXHM_Insp_Amp_32_iv1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    eta6 = pow(eta,6)
    eta8 = pow(eta,8)
    S2 = pow(S,2)
    S3 = pow(S,3)
    noSpin = sqrt(1. - 3.*eta)*(0.019069933430190773 - 0.19396651989685837*eta + 11.95224600241255*eta2 - 158.90113442757382*eta3 + 1046.65239329071*eta4 - 3476.940285294999*eta5 + 4707.249209858949*eta6)
    eqSpin = sqrt(1. - 3.*eta)*S*(0.0046910348789512895 + 0.40231360805609434*eta - 0.0038263656140933152*S + 0.018963579407636953*S2 + eta2*(-1.955352354930108 + 2.3753413452420133*S - 0.9085620866763245*S3) + 0.02738043801805805*S3 + eta3*(7.977057990568723 - 7.9259853291789515*S + 0.49784942656123987*S2 + 5.2255665027119145*S3))
    uneqSpin = 0.058560321425018165*pow(w["dchi"],2)*(1. - 19.936477485971217*eta2)*eta2 + 1635.4240644598524*w["dchi"]*eta8*delta + 0.2735219358839411*w["dchi"]*eta2*S*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_32_iv2(w):
    """IMRPhenomXHM_Insp_Amp_32_iv2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta8 = pow(eta,8)
    S2 = pow(S,2)
    S3 = pow(S,3)
    noSpin = sqrt(1. - 3.*eta)*(0.024621376891809633 - 0.09692699636236377*eta + 2.7200998230836158*eta2 - 16.160563094841066*eta3 + 32.930430889650836*eta4)
    eqSpin = sqrt(1. - 3.*eta)*S*(0.008522695567479373 - 1.1104639098529456*eta2 - 0.00362963820787208*S + 0.016978054142418417*S2 + eta*(0.24280554040831698 + 0.15878436411950506*S - 0.1470288177047577*S3) + 0.029465887557447824*S3 + eta3*(4.649438233164449 - 0.7550771176087877*S + 0.3381436950547799*S2 + 2.5663386135613093*S3))
    uneqSpin = -0.007061187955941243*pow(w["dchi"],2)*(1. - 2.024701925508361*eta2)*eta2 + 215.06940561269835*w["dchi"]*eta8*delta + 0.1465612311350642*w["dchi"]*eta2*S*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_32_iv3(w):
    """IMRPhenomXHM_Insp_Amp_32_iv3 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta8 = pow(eta,8)
    S2 = pow(S,2)
    S3 = pow(S,3)
    noSpin = (sqrt(1. - 3.*eta)*(-0.006150151041614737 + 0.017454430190035*eta + 0.02620962593739105*eta2 - 0.019043090896351363*eta3))/(-0.2655505633361449 + eta)
    eqSpin = sqrt(1. - 3.*eta)*S*(0.011073381681404716 + 0.00347699923233349*S + eta*S*(0.05592992411391443 - 0.15666140197050316*S2) + 0.012079324401547036*S2 + eta2*(0.5440307361144313 - 0.008730335213434078*S + 0.04615964369925028*S2 + 0.6703688097531089*S3) + 0.016323101357296865*S3)
    uneqSpin = -0.020140175824954427*pow(w["dchi"],2)*(1. - 12.675522774051249*eta2)*eta2 - 417.3604094454253*w["dchi"]*eta8*delta + 0.10464021067936538*w["dchi"]*eta2*S*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_44_iv1(w):
    """IMRPhenomXHM_Insp_Amp_44_iv1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    S2 = pow(S,2)
    noSpin = sqrt(1. - 3.*eta)*(0.06190013067931406 + 0.1928897813606222*eta + 1.9024723168424225*eta2 - 15.988716302668415*eta3 + 35.21461767354364*eta4)
    eqSpin = sqrt(1. - 3.*eta)*S*(0.011454874900772544 + 0.044702230915643903*S + eta*(0.6600413908621988 + 0.12149520289658673*S - 0.4482406547006759*S2) + 0.07327810908370004*S2 + eta2*(-2.1705970511116486 - 0.6512813450832168*S + 1.1237234702682313*S2))
    uneqSpin = 0.4766851579723911*w["dchi"]*(1. - 15.950025762198988*eta2)*eta2 + 0.127900699645338*pow(w["dchi"],2)*(1. - 15.79329306044842*eta2)*eta2
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_44_iv2(w):
    """IMRPhenomXHM_Insp_Amp_44_iv2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    S2 = pow(S,2)
    S3 = pow(S,3)
    noSpin = 0.08406011695496626 - 0.1469952725049322*eta + 0.2997223283799925*eta2 - 1.2910560244510723*eta3
    eqSpin = (0.023924074703897662 + 0.26110236039648027*eta - 1.1536009170220438*eta2)*S + (0.04479727299752669 - 0.1439868858871802*eta + 0.05736387085230215*eta2)*S2 + (0.06028104440131858 - 0.4759412992529712*eta + 1.1090751649419717*eta2)*S3
    uneqSpin = 0.10346324686812074*pow(w["dchi"],2)*(1. - 16.135903382018213*eta2)*eta2 + 0.2648241309154185*w["dchi"]*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Insp_Amp_44_iv3(w):
    """IMRPhenomXHM_Insp_Amp_44_iv3 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["chiPNHat"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    S2 = pow(S,2)
    noSpin = 0.08212436946985402 - 0.025332770704783136*eta - 3.2466088293309885*eta2 + 28.404235115663706*eta3 - 111.36325359782991*eta4 + 157.05954559045156*eta5
    eqSpin = S*(0.03488890057062679 + 0.039491331923244756*S + eta*(-0.08968833480313292 - 0.12754920943544915*S - 0.11199012099701576*S2) + 0.034468577523793176*S2)
    uneqSpin = 0.2062291124580944*w["dchi"]*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_21_int1(w):
    """IMRPhenomXHM_Inter_Amp_21_int1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    S2 = pow(S,2)
    noSpin = sqrt(eta - 4.*eta2)*(21.256776327599113 - 25.594352690383847*eta + 30.14761650482866*eta2)
    eqSpin = sqrt(eta - 4.*eta2)*S*(-11.262044985632757 - 1.8167045597937677*S + eta*(-1.1798437990445079 + 6.344825546437461*S - 4.881427482271166*S2))
    uneqSpin = -3.6366100759176696*pow(w["dchi"],2)*(1. - 4.*eta)*eta - 31.60048733143782*(w["dchi"])*eta2*(1. + 2.1502870640831855*eta2)
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_21_int2(w):
    """IMRPhenomXHM_Inter_Amp_21_int2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    noSpin = sqrt(eta - 4.*eta2)*(19.15445065708005 - 21.13596229438309*eta + 29.742565944285772*eta2)
    eqSpin = sqrt(eta - 4.*eta2)*S*(-12.766814596085734 - 2.123816950673979*S + eta*(-2.913184982025043 + 6.006571549661901*S))
    uneqSpin = -25.856046423804255*(w["dchi"])*eta2*(1. + 5.7871199275552*eta2)
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_33_int1(w):
    """IMRPhenomXHM_Inter_Amp_33_int1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta6 = pow(eta,6)
    noSpin = sqrt(eta - 4.*eta2)*(27.927652424857733 - 133.56611389260297*eta + 974.8550901501316*eta2 - 3744.785831952632*eta3 + 5621.897260910284*eta4)
    eqSpin = sqrt(eta - 4.*eta2)*S*(7.348313807306079 + eta*(-60.248696675045565 - 37.07212326362276*S) + 5.059236579431119*S + eta2*(159.68630712802727 + 83.33807316873204*S))
    uneqSpin = 1412.367880056888*(w["dchi"])*eta6
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_33_int2(w):
    """IMRPhenomXHM_Inter_Amp_33_int2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta6 = pow(eta,6)
    noSpin = sqrt(eta - 4.*eta2)*(20.162169689041903 - 18.666422946967764*eta + 53.04107631052987*eta2)
    eqSpin = sqrt(eta - 4.*eta2)*S*(3.896260108714186 + eta*(-33.707998325000965 - 61.1244771077077*S) + 4.878506403725656*S + eta2*(91.31681057861915 + 196.40535070402336*S))
    uneqSpin = 1637.4256048973248*(w["dchi"])*eta6
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_32_int1(w):
    """IMRPhenomXHM_Inter_Amp_32_int1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    eta6 = pow(eta,6)
    noSpin = sqrt(eta - 3.*eta2)*(6.523612598187996 - 56.93956111746338*eta + 1021.6414686597869*eta2 - 12107.114370361525*eta3 + 76320.90587515048*eta4 - 244144.92645448362*eta5 + 321790.55131499085*eta6)
    eqSpin = sqrt(eta - 3.*eta2)*S*(2.9649243713119895 + eta3*(1790.8363334078751 - 5438.911035114849*S) + eta*(-37.87005271181108 - 126.1263286618178*S) + 4.063724538613828*S + eta2*(48.39743086535961 + 1341.2619677741804*S) + eta4*(-5200.659417644607 + 7369.386205324284*S))
    uneqSpin = eta2*(-0.4386152975075188*(pow(w["chi1L"],2) - 2.*w["chi1L"]*w["chi2L"] + pow(w["chi2L"],2)) + (w["chi2L"]*(3.6527252109313233 - 7.324266404418883*S) + w["chi1L"]*(-3.6527252109313233 + 7.324266404418883*S))*delta)
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_32_int2(w):
    """IMRPhenomXHM_Inter_Amp_32_int2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    S2 = pow(S,2)
    noSpin = sqrt(eta - 3.*eta2)*(5.941845842405418 - 31.905244419036794*eta + 271.105632998832*eta2 - 2113.9652334868965*eta3 + 6214.038393898584*eta4)
    eqSpin = sqrt(eta - 3.*eta2)*S*(-2.726472456645038 + 2.9454485454761827*S + eta3*(10581.664858726683 - 8474.190197512324*S - 11680.937129551317*S2) + eta*(98.08119212251981 - 119.88112323140916*S - 145.5079981415436*S2) + 3.5684571473795095*S2 + eta2*(-1595.8027347570667 + 1686.7137359336039*S + 2139.8290160628144*S2) + eta4*(-21488.25117198268 + 13866.428366595079*S + 20863.270079587106*S2))
    uneqSpin = 0.0038732029045487884*(w["dchi"])*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_44_int1(w):
    """IMRPhenomXHM_Inter_Amp_44_int1 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    noSpin = sqrt(eta - 3.*eta2)*(10.804555518381166 - 72.3834734399584*eta + 540.0541240482852*eta2 - 2612.999845214264*eta3 + 4779.096001663427*eta4)
    eqSpin = sqrt(eta - 3.*eta2)*S*(4.26336253142121 + eta*(-47.94914754514519 - 39.31284390368824*S) + 3.0973959822174297*S + eta2*(119.70401520575753 + 106.91295627237112*S))
    uneqSpin = 0.7262636326998003*pow(w["dchi"],2)*(1. - 4.*eta)*eta + 3.001401833124412*(w["dchi"])*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_44_int2(w):
    """IMRPhenomXHM_Inter_Amp_44_int2 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    noSpin = sqrt(eta - 3.*eta2)*(9.020721305469884 - 53.221883492311235*eta + 508.07176447172264*eta2 - 3194.0620894511508*eta3 + 6769.9274392345915*eta4)
    eqSpin = sqrt(eta - 3.*eta2)*S*(3.256591670091969 + eta*(-38.38922554651356 - 25.286684856422735*S) + 2.374434219852751*S + eta2*(96.41777041220982 + 64.74544118094362*S))
    uneqSpin = 3.2337593375595417*(w["dchi"])*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_21_int0(w):
    """IMRPhenomXHM_Inter_Amp_21_int0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    noSpin = 0.872895771366973 + 441.76285124642845*eta - 24617.068739152524*eta2 + 518054.9485981792*eta3
    eqSpin = S*(-0.0720494539485585 + eta*(-173.67847091983123 - 113.29725582509889*S) - 0.2687302438646897*S + eta2*(3571.0393588230045 + 2640.919925429635*S))
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_21_dint0(w):
    """IMRPhenomXHM_Inter_Amp_21_dint0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    noSpin = -0.8535048463050732 - 93.1876950411214*eta + 13641.071903017495*eta2 - 337621.44851304166*eta3
    eqSpin = S*(-1.2067842398131878 + eta2*(-1972.284151572111 - 8172.057025783849*S) - 0.26539816223182355*S + eta*(77.26350785961219 + 189.63365484152857*S))
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_33_int0(w):
    """IMRPhenomXHM_Inter_Amp_33_int0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    noSpin = 1.5852399637975103 + 549.5183711492834*eta - 34257.76380246282*eta2 + 743142.8286902909*eta3
    eqSpin = S*(0.7436306553052219 + eta*(-89.49451655594787 - 174.5730646548662*S) + 0.4253024979725725*S + eta2*(1185.1654325913717 + 6510.983041407191*S))
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_33_dint0(w):
    """IMRPhenomXHM_Inter_Amp_33_dint0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    noSpin = -4.691600252198376 + 101.4338937535679*eta + 9262.994550540048*eta2 - 310993.1309846956*eta3
    eqSpin = S*(-4.198232394219111 + eta2*(-28714.904192060643 - 5100.09336069277*S) - 0.40986595512314733*S + eta*(734.7118618746317 + 292.04566260701574*S))
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_32_int0(w):
    """IMRPhenomXHM_Inter_Amp_32_int0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    S2 = pow(S,2)
    S3 = pow(S,3)
    noSpin = 0.24794156582503746 + 115.81823862983131*eta - 6626.167995915723*eta2 + 141004.29332593994*eta3
    eqSpin = (0.21144389781375486 + 35.10041265469983*eta - 1794.2301585086836*eta2)*S + (0.2781735549493081 - 37.038950686633*eta + 1258.628375238807*eta2)*S2 + (0.23428222791962147 - 63.98011009365723*eta + 2118.213562899934*eta2)*S3
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_32_dint0(w):
    """IMRPhenomXHM_Inter_Amp_32_dint0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    noSpin = -0.3391808620221253 - 14.604141885467747*eta + 3694.1706648870427*eta2 - 95482.02951271653*eta3
    eqSpin = S*(-1.2844502090793946 + eta2*(-5018.762853306415 - 6332.389157828062*S) - 1.2356159239385598*S + eta*(149.04865679660233 + 188.2052849646003*S))
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_44_int0(w):
    """IMRPhenomXHM_Inter_Amp_44_int0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    S2 = pow(S,2)
    S3 = pow(S,3)
    noSpin = 0.5664660641971224 + 185.58965113823874*eta - 11458.768824989507*eta2 + 249386.7511724409*eta3
    eqSpin = (0.1741768776210781 - 9.365114803167128*eta + 703.2622732011035*eta2)*S + (0.20169229783048184 - 62.13147149352512*eta + 2833.5738711424974*eta2)*S2 + (0.4423803798742513 - 23.60535149579996*eta - 994.9241585715828*eta2)*S3
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def Inter_Amp_44_dint0(w):
    """IMRPhenomXHM_Inter_Amp_44_dint0 (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    noSpin = -1.796444922382065 + 111.51170611049032*eta - 1728.7493675776548*eta2
    eqSpin = S*(-1.842119860613924 + eta2*(-11235.484645624338 - 2927.019210835522*S) - 0.36655273031432567*S + eta*(312.34531117524097 + 128.64488103364167*S))
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_21_alambda(w):
    """IMRPhenomXHM_RD_Amp_21_alambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    S2 = pow(S,2)
    noSpin = sqrt(eta - 4.*eta2)*(0.00734983387668636 - 0.0012619735607202085*eta + 0.01042318959002753*eta2)
    eqSpin = sqrt(eta - 4.*eta2)*S*(-0.004839645742570202 - 0.0013927779195756036*S + eta2*(-0.054621206928483663 + 0.025956604949552205*S + 0.020360826886107204*S2))
    uneqSpin = -0.018115657394753674*w["dchi"]*eta2*(1. - 10.539795474715346*eta2*delta)
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_21_lambda(w):
    """IMRPhenomXHM_RD_Amp_21_lambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    noSpin = 0.5566284518926176 + 0.12651770333481904*eta + 1.8084545267208734*eta2
    eqSpin = (0.29074922226651545 + eta2*(-2.101111399437034 - 3.4969956644617946*S) + eta*(0.059317243606471406 - 0.31924748117518226*S) + 0.27420263462336675*S)*S
    uneqSpin = 1.0122975748481835*w["dchi"]*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_33_alambda(w):
    """IMRPhenomXHM_RD_Amp_33_alambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1-4*eta)
    eta2 = pow(eta,2)
    eta4 = pow(eta,4)
    noSpin = sqrt(eta - 4.*eta2)*(0.013700854227665184 + 0.01202732427321774*eta + 0.0898095508889557*eta2)
    eqSpin = sqrt(eta - 4.*eta2)*(0.0075858980586079065 + eta*(-0.013132320758494439 - 0.018186317026076343*S) + 0.0035617441651710473*S)*S
    uneqSpin = eta4*(w["chi2L"]*(-0.09802218411554885 - 0.05745949361626237*S) + w["chi1L"]*(0.09802218411554885 + 0.05745949361626237*S) + eta2*(w["chi1L"]*(-4.2679864481479886 - 11.877399902871485*S) + w["chi2L"]*(4.2679864481479886 + 11.877399902871485*S))*delta)
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_33_lambda(w):
    """IMRPhenomXHM_RD_Amp_33_lambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1-4*eta)
    eta2 = pow(eta,2)
    S2 = pow(S,2)
    noSpin = 0.7435306475478924 - 0.06688558533374556*eta + 1.471989765837694*eta2
    eqSpin = S*(0.19457194111990656 + 0.07564220573555203*S + eta*(-0.4809350398289311 + 0.17261430318577403*S - 0.1988991467974821*S2))
    uneqSpin = 1.8881959341735146*w["dchi"]*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_32_alambda(w):
    """IMRPhenomXHM_RD_Amp_32_alambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    eta6 = pow(eta,6)
    noSpin = 0.00012587900257140724 + 0.03927886286971654*eta - 0.8109309606583066*eta2 + 8.820604907164254*eta3 - 51.43344812454074*eta4 + 141.81940900657446*eta5 - 140.0426973304466*eta6
    eqSpin = S*(-0.00006001471234796344 + eta4*(-0.7849112300598181 - 2.09188976953315*S) + eta2*(0.08311497969032984 - 0.15569578955822236*S) + eta*(-0.01083175709906557 + 0.00568899459837252*S) - 0.00009363591928190229*S + 1.0670798489407887*eta3*S)
    uneqSpin = -0.04537308968659669*pow(w["dchi"],2)*eta2*(1. - 8.711096029480697*eta + 18.362371966229926*eta2) + w["dchi"]*(-297.36978685672733 + 3103.2516759087644*eta - 10001.774055779177*eta2 + 9386.734883473799*eta3)*eta6
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_32_lambda(w):
    """IMRPhenomXHM_RD_Amp_32_lambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    noSpin = (sqrt(1. - 3.*eta)*(0.0341611244787871 - 0.3197209728114808*eta + 0.7689553234961991*eta2))/(0.048429644168112324 - 0.43758296068790314*eta + eta2)
    eqSpin = sqrt(1. - 3.*eta)*S*(0.11057199932233873 + eta2*(25.536336676250748 - 71.18182757443142*S) + 9.790509295728649*eta*S + eta3*(-56.96407763839491 + 175.47259563543165*S))
    uneqSpin = -5.002106168893265*pow(w["dchi"],2)*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_44_alambda(w):
    """IMRPhenomXHM_RD_Amp_44_alambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    S2 = pow(S,2)
    noSpin = sqrt(eta - 3.*eta2)*(0.007904587819112173 + 0.09558474985614368*eta - 2.663803397359775*eta2 + 28.298192768381554*eta3 - 136.10446022757958*eta4 + 233.23167528016833*eta5)
    eqSpin = sqrt(eta - 3.*eta2)*S*(0.0049703757209330025 + 0.004122811292229324*S + eta*(-0.06166686913913691 + 0.014107365722576927*S)*S + eta2*(-0.2945455034809188 + 0.4139026619690879*S - 0.1389170612199015*S2) + eta3*(0.9225758392294605 - 0.9656098473922222*S + 0.19708289555425246*S2) + 0.000657528128497184*S2)
    uneqSpin = 0.00659873279539475*w["dchi"]*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_44_lambda(w):
    """IMRPhenomXHM_RD_Amp_44_lambda (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    eta3 = pow(eta,3)
    eta4 = pow(eta,4)
    eta5 = pow(eta,5)
    eta6 = pow(eta,6)
    eta7 = pow(eta,7)
    noSpin = 0.7702864948772887 + 32.81532373698395*eta - 1625.1795901450212*eta2 + 31305.458876573215*eta3 - 297375.5347399236*eta4 + 1.4726521941846698e6*eta5 - 3.616582470072637e6*eta6 + 3.4585865843680725e6*eta7
    eqSpin = (-0.03011582009308575*S + 0.09034746027925727*eta*S + 1.8738784391649446*eta2*S - 5.621635317494836*eta3*S)/(-1.1340218677260014 + S)
    uneqSpin = 0.959943270591552*pow(w["dchi"],2)*eta2 + 0.853573071529436*w["dchi"]*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_21_sigma(w):
    """IMRPhenomXHM_RD_Amp_21_sigma (122018)."""
    total = 0.0
    eta = w["eta"]
    S = w["STotR"]
    delta=sqrt(1.-4.*eta)
    eta2 = pow(eta,2)
    noSpin = 1.2922261617161441 + 0.0019318405961363861*eta
    eqSpin = (0.04927982551108649 - 0.6703778360948937*eta + 2.6625014134659772*eta2)*S
    uneqSpin = 1.2001101665670462*(w["chi1L"] + pow(w["chi1L"],2) - 2.*w["chi1L"]*w["chi2L"] + (-1. + w["chi2L"])*w["chi2L"])*eta2*delta
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_33_sigma(w):
    """IMRPhenomXHM_RD_Amp_33_sigma (122018)."""
    total = 0.0
    noSpin = 1.3
    eqSpin = 0.
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_32_sigma(w):
    """IMRPhenomXHM_RD_Amp_32_sigma (122018)."""
    total = 0.0
    noSpin = 1.33
    eqSpin = 0.
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


def RD_Amp_44_sigma(w):
    """IMRPhenomXHM_RD_Amp_44_sigma (122018)."""
    total = 0.0
    noSpin = 1.33
    eqSpin = 0.
    uneqSpin = 0.
    total = noSpin + eqSpin + uneqSpin
    return total


